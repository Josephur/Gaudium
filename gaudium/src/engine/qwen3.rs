//! Intel Gaudi 2 execution engine for Qwen3 & Qwen3.5/3.8 dense models
//! (`Qwen3-8B` BF16 full-attention AND `Qwen3.8-27B` BF16 hybrid Gated DeltaNet + full-attention).
//!
//! Architecture ("Verified Core, Rust Shell"):
//! - All HBM capacity checks & 5-category accounting go through `core::hbm` (`HbmLedgerGuard`) and
//!   `AllocGuard` (zero dynamic device allocation after sealing).
//! - All context/token admission and remaining-budget bounds go through `core::budget::SequenceBudget`.
//! - All channel lane permutations (`W_v`, `qn_w`, `kn_w`, `conv_w`, `norm_w`) use Bend-verified
//!   `verified::lane128` / `verified::lane256`.
//! - All Synapse graphs are constructed via `GraphBuilder` (100% fingerprint coverage, normalized
//!   TPC-C ELF hashing, immediate `synGraphDestroy`, pre-validated zero-alloc `PreparedLaunch`).
//!
//! Execution design:
//! - **Prefill**: generic single-layer recipes (`attn_layer` and `linear_layer`, `T <= MAX_PREFILL_TILE`)
//!   reused across all layers by binding per-layer weights, KV caches, and ping-pong GDN states,
//!   followed by a shared `T = 1` readout recipe bound directly to the last prompt token's hidden row.
//! - **Decode**: one monolithic `n_layers`-deep step recipe (`T = 1`) with fused
//!   `gaudium_fused_add_norm` and ping-pong `PreparedLaunch`es (`[parity 0, parity 1]`) —
//!   **one `synLaunch` per token** with zero per-step allocations or state copies.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::core::budget::SequenceBudget;
use crate::engine::direct_gdn;
use crate::engine::packer::WeightPacker;
use crate::engine::qwen3_traffic;
use crate::engine::rope;
use crate::kernels::KernelEnv;
use crate::live_report::LiveReporter;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::safetensors::SafetensorsStore;
use crate::sampler::{sample_row, SampleParams};
use crate::synapse::device::{HbmArena, HpuDevice, PinnedBuf};
use crate::synapse::ffi::{SynDataType, SynapseApi};
use crate::synapse::graph::{CompiledRecipe, GraphBuilder, PreparedLaunch, TensorId};
use crate::synapse::ops::u32_params;
use crate::synapse::recipe_cache::RecipeCache;
use crate::verified::{align_up, HbmCat};

pub mod prefill;
// prefix reuse across requests: kept positions, their device slots
#[path = "prefix_cache.rs"]
pub mod prefix_cache;
// prefix reuse from host memory: what is copied between the device and the store, and when
#[path = "host_tier.rs"]
pub mod host_tier;
// prefix parking: displaced prompts kept in device memory beside the one lane
#[path = "park_tier.rs"]
pub mod park_tier;
#[path = "request_reset.rs"]
mod request_reset;
// [kv8] FP8 K/V caches of the trunk's attention
#[path = "kv8.rs"]
pub mod kv8;
mod vision_hooks;

/// KV cache chunk length (matches `CHUNK = 4096` in `attn_prep_gaudi2.c`).
pub const KV_CHUNK: u64 = 4096;

/// The chunk count of the recipe a step takes that reaches `rows` cache rows, in a context of
/// `max_chunks` chunks: the chunks the rows need, past 64 of them rounded up to a count the
/// context has recipes for (`core::chunks`).
pub(crate) fn chunks_for(rows: u64, max_chunks: u64) -> u64 {
    crate::core::chunks::recipe_chunks(rows.div_ceil(KV_CHUNK), max_chunks)
}

/// The two Direct program sets: one page of K/V at 4,096 positions, and the paged attention of
/// every longer context, built for at least this many positions (the checkpoint's native RoPE
/// limit) and for the served context above it.
pub(crate) const DIRECT_LONG_CTX: u64 = 262_144;
/// The K/V pages the compact-statistics fold of a paged prompt tile takes: it keeps one
/// 256-byte weight vector per page in the 16 KiB of VLM its reciprocal tables leave. A layout of
/// more pages folds with the plain statistics, whose fold keeps none.
pub(crate) const DIRECT_COMPACT_PAGES: u64 = 64;
/// The positions Qwen3.8 Direct can address: every whole page a signed 32-bit position (the
/// kernels' cursors and row indices) holds. The memory plan decides what fits below it.
pub(crate) const DIRECT_REACH: u64 = (i32::MAX as u64 / KV_CHUNK) * KV_CHUNK;
/// Whether `n` positions are a whole number of K/V pages, at least one: a context the Direct
/// layout can be planned for (its memory decides whether it fits).
pub(crate) fn direct_context_pages(n: u64) -> bool {
    n >= KV_CHUNK && n.is_multiple_of(KV_CHUNK)
}
/// The contexts Qwen3.8 Direct serves: every multiple of 4,096 positions its 32-bit positions
/// address. A context above 4,096 runs the long programs, limited to the context asked; whether
/// it fits is the memory plan's answer. Keep this admission check available to server preflight
/// on every platform.
// TODO(rusty-bends-overhaul): a served context is a whole number of K/V pages, at least one,
// and every position in it fits a signed 32-bit index.
pub(crate) fn direct_context_supported(n: u64) -> bool {
    direct_context_pages(n) && n <= DIRECT_REACH
}
/// Maximum prefill tile width pre-planned into the activation scratch arena.
pub const MAX_PREFILL_TILE: u64 = prefill::TILE_MAX;

/// The prefill tile at row `pos` with `left` prompt rows to go, as the prefill runs it: the
/// prompt rows it takes, its width and the KV chunks its attention reads, by the rule every
/// family shares (`prefill_shapes::ladder_tile`): a full tile, or the prompt's last rows padded
/// up the ladder (split into smaller ladder tiles at the context's end); `pad == false` (see
/// [`q3_tile_pads`]) runs the last rows unpadded. A prefix reuse resumes on a tile boundary, so a
/// prompt's tiles are the ones from row 0.
///
/// The padded rows are computed past the prompt's end and nothing reads them: each attention
/// layer's K / V rows there are written again by the decode step of their position before any
/// read (and a causal row never reads a later one); a DeltaNet layer's kernels stop at the
/// tile's valid rows (`pf_rows`) in both forms (plain and chunked MME), so its states take the
/// prompt's rows only; the routed experts
/// count and stage the prompt's rows only; the head reads the last prompt row.
pub(crate) fn q3_tile_at(
    pos: u64,
    left: u64,
    tile: u64,
    max_ctx: u64,
    max_chunks: u64,
    pad: bool,
) -> (u64, u64, u64) {
    let (rows, t) =
        crate::engine::prefill_shapes::ladder_tile(left, tile, max_ctx.saturating_sub(pos), pad);
    (rows, t, chunks_for(pos + t, max_chunks))
}

/// Whether a load's prefill pads its last tiles up the ladder: not under calibration, whose
/// statistics take every row of a tile. Both DeltaNet forms stop at a tile's valid rows (the
/// plain form's prep and recurrence, the chunked MME form's prep and gate), so a padded row
/// reaches no recurrent or conv state.
// TODO(rusty-bends-overhaul): pads only if no recurrent layer of the load runs a kernel that
// takes rows past the tile's valid rows into its state.
pub(crate) fn q3_tile_pads(calibrating: bool) -> bool {
    !calibrating
}

/// Every `(tile width, chunks)` a prefill of a prompt of up to `max_ctx` rows runs.
pub(crate) fn q3_tile_keys(
    max_ctx: u64,
    tile: u64,
    max_chunks: u64,
    pad: bool,
) -> std::collections::BTreeSet<(u64, u64)> {
    crate::engine::prefill_shapes::every_prompt(
        max_ctx,
        crate::engine::prefill_shapes::Starts::Zero { cap: tile },
        |pos, left| {
            let (rows, t, nch) = q3_tile_at(pos, left, tile, max_ctx, max_chunks, pad);
            (rows, (t, nch))
        },
    )
}

/// The widths below the full tile whose recipes a load takes from the cache at its first chunk
/// count (`--build-cache` compiles them): the narrower widths of `keys` with padding, every row
/// count 1 .. tile-1 without.
pub(crate) fn q3_tail_widths(
    keys: &std::collections::BTreeSet<(u64, u64)>,
    tile: u64,
    pads: bool,
) -> Vec<u64> {
    if pads {
        let w: std::collections::BTreeSet<u64> =
            keys.iter().map(|k| k.0).filter(|&t| t < tile).collect();
        w.into_iter().collect()
    } else {
        (1..tile).collect()
    }
}

/// The attention recipes of narrower tiles at later chunk counts that `--build-cache` compiles:
/// with padding every such key a prompt runs; without it the last chunk count of each width (the
/// largest workspace one can need; the ones between are compiled on first use).
// TODO(rusty-bends-overhaul): with pads, every (width, chunks) a prefill launches is the full
// tile (built at every chunk count by `settle`), a tail width at chunk 1, or in this set.
pub(crate) fn q3_later_attn_keys(
    keys: &std::collections::BTreeSet<(u64, u64)>,
    tile: u64,
    max_chunks: u64,
    pads: bool,
    tails: &[u64],
) -> Vec<(u64, u64)> {
    if max_chunks <= 1 {
        return Vec::new();
    }
    if pads {
        keys.iter()
            .copied()
            .filter(|&(t, nch)| t < tile && nch > 1)
            .collect()
    } else {
        tails.iter().map(|&t| (t, max_chunks)).collect()
    }
}

/// Byte offset, in the prefill cursor buffer, of the tile's `pf_rows` pair `[0, valid rows]`
/// (the state slot and the rows a DeltaNet kernel takes; the cursor itself is at 0, the
/// wavefront's second set's in its own buffer).
pub(crate) const PF_ROWS_OFF: u64 = 128;

/// Writes a prefill tile's `pf_rows` pair `[state slot 0, valid rows]` (little-endian i32) into
/// `out` (8 bytes).
pub(crate) fn stage_pf_rows(out: &mut [u8], rows: u64) -> Result<(), String> {
    let r = i32::try_from(rows).map_err(|_| format!("prefill tile of {rows} rows exceeds the device range"))?;
    out[..4].copy_from_slice(&0i32.to_le_bytes());
    out[4..8].copy_from_slice(&r.to_le_bytes());
    Ok(())
}
/// Minimum pre-planned shared workspace bytes so lazily compiled remainder tiles never need HBM allocs.
pub(crate) const MIN_SHARED_WORKSPACE_BYTES: u64 = 256 * 1024 * 1024;
/// Reusable host pinned staging buffer size for chunked weight uploads.
const STAGE_BUF_BYTES: usize = 64 * 1024 * 1024;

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
    pub ple_tier: Option<crate::engine::qwen4_ple_tier::PleTier>,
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
    pub spec: Option<spec::SpecConfig>,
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
    /// kept on the device so that a later request resumes there (`engine/prefix_cache.rs`).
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
    /// Optional shared slot populated if [`HpuDevice::drop`] fails to confirm clean teardown.
    pub teardown_err: Option<std::sync::Arc<std::sync::Mutex<Option<String>>>>,
    /// Asks this load to end before the engine is ready (an unload, a switch to another model).
    pub load_stop: crate::signals::LoadStop,
}

impl Qwen3Config {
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
            prefill_tile: MAX_PREFILL_TILE,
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
            park: crate::prefix_park::config_for(None),
            prompt_store: crate::prompt_store::config(),
            host_cache: None,
            cache_ram_asked: false,
            kv_dtype: crate::verified::KvDtype::KvBf16,
            kv_fp8_values: None,
            rope_scaling: rope::RopeScaling::Auto,
            kv_scales: None,
            kv_calibrate: false,

            lanes: 1,
            embed_mode: false,
            embed_batch: crate::engine::embed::DEFAULT_EMBED_BATCH,
            embed_pooling: None,
            teardown_err: None,
            load_stop: crate::signals::LoadStop::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen3GenParams {
    /// Private proposal callback for an admitted DFusion engine.
    pub dfusion: Option<crate::dfusion::Tap>,
    pub max_new: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u64,
    pub min_p: f32,
    pub seed: u64,
    pub stop_on_eos: bool,
    pub extra_eos_ids: Vec<i32>,
    /// Teacher forcing for exactness checks: when set, generated position `i` continues with
    /// `force_tokens[i]` instead of the engine's own greedy token, and every position where the
    /// two differ is recorded in `Qwen3GenReport::forks` with both BF16 logits.
    pub force_tokens: Option<Vec<i32>>,
    /// Sampled speculative requests: the drafter draws its drafts with the verify's position
    /// noise on its own scores (DSpine's coupled walk). Never changes the tokens, only how many
    /// drafts are accepted. `false`: the drafter's greedy chain.
    pub coupled: bool,
    /// Coupled drafts also apply top-k / top-p / min-p to the drafter's candidates.
    pub draft_trunc: bool,
    /// Debug check: every row the card samples is sampled again on the host from the card's own
    /// logits with the bit-exact CPU twin; rows and mismatches are counted in the report.
    /// Runs one launch at a time.
    pub sample_check: bool,
    /// Run this request on the non-speculative `K = 0` path of an engine loaded with `--spec`
    /// (the exactness reference of the speculative stream, without a second engine load).
    pub non_speculative: bool,
    /// Measurement runs on an engine loaded with several `--draft-k` widths: verify exactly this
    /// many drafts per launch (one of the listed widths) instead of the width policy's choice.
    pub spec_k: Option<u64>,
    /// [step] Measurement: verify exactly this many drafts in every launch of the request (one
    /// of the engine's `--draft-k` widths) instead of letting the width policy choose.
    pub force_draft_k: Option<u64>,
    /// [step] Run the `K = 0` decode of this request as the plain loop (one host round trip per
    /// token) even where the enqueue-ahead loop applies: the reference of `--compare-k0`.
    pub k0_plain: bool,
    /// The request may resume its prefill from state the engine holds for a prefix of its prompt
    /// (`false`: a cold prefill from position 0, the reference a resumed one is identical to).
    pub cache_prompt: bool,
    /// The server reads the start of a chat's next turn ahead ([`prefix_cache::Reuse::Ahead`]).
    pub read_ahead: bool,
    /// It goes on from no row that was only read ahead ([`prefix_cache::Reuse::Asked`]): a card owner's
    /// copy of what [`steer::Request::steered`](crate::steer::Request::steered) says.
    pub asked_only: bool,
    /// Presence / frequency / repetition penalties and the logit bias (`sampler_penalty`). An
    /// active set runs the request on the host-picked `K = 0` path (`pen_path_allowed`).
    pub penalties: crate::sampler_penalty::Penalties,
    /// The reply's own tokens at the end of the prompt: a reply resumed as a new generation after
    /// a thinking budget's forced close is prompted with the reasoning it kept and the marker.
    /// The penalties count them as generated (`PenaltyState::resume`); empty for any other
    /// request.
    pub pen_carried: Vec<i32>,
    /// The reply's grammar (`response_format`, strict tools: `crate::grammar`). A constrained
    /// request runs on the host-picked `K = 0` path too (`gram_host_pick`), each position masked
    /// to the tokens the grammar admits.
    pub grammar: Option<std::sync::Arc<crate::grammar::constraint::Plan>>,
    /// Per-token log-probabilities: every emitted token's entry goes to this tap before the
    /// token goes to `on_token` (`None`: the request does not ask; nothing is read back).
    pub logprobs: Option<crate::logprobs::LogprobTap>,
    /// Ghost drafts (`crate::ghost`): every chain speculative step's drafts go to this tap while
    /// the step runs (`None`: the request does not ask; nothing more is read back).
    pub ghost: Option<crate::ghost::GhostTap>,
    /// The readouts of the features on the NIC cores (`--context-radar`): what they compute for
    /// this request's decode steps goes to this tap (`None`: the request does not ask; the
    /// cores are sent nothing for it).
    pub insight: Option<crate::nic::insight::InsightTap>,
    /// Steering (`--steer`): the request's own control, and the verdict its runs share (`None`:
    /// the live control, and a verdict for each run).
    pub steer: Option<crate::steer::Request>,
}

impl Qwen3GenParams {
    /// The recipe verifier emits its own accepted tokens. Only the plain loop applies
    /// each forced ID before the next row and scores the reference continuation.
    fn recipe_drafter(&self, available: bool) -> bool {
        // TODO(rusty-bends-overhaul): every replay row consumes the reference prefix.
        self.force_tokens.is_none()
            && crate::verified::spec_request_runs_drafter(available, self.non_speculative)
    }

    /// The request's own steering control (`gaudium_steer`), if it named one.
    pub fn steer_ask(&self) -> Option<crate::steer::Ask> {
        self.steer.as_ref().and_then(|s| s.ask)
    }

    /// What the request may take over, and what becomes of the rows it reads.
    pub fn reuse(&self) -> prefix_cache::Reuse {
        use prefix_cache::Reuse;
        let asked_only = self.asked_only || self.steer.as_ref().is_some_and(crate::steer::Request::steered);
        match (self.read_ahead, asked_only) {
            (true, _) => Reuse::Ahead,
            (false, true) => Reuse::Asked,
            (false, false) => Reuse::Keep,
        }
        .only_if(self.cache_prompt)
    }

    /// Sets that again from a card owner's copy ([`prefix_cache::Reuse::word`]).
    pub(crate) fn set_reuse(&mut self, word: u8) -> std::io::Result<()> {
        use prefix_cache::Reuse;
        let reuse = Reuse::of_word(word).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid prompt reuse"))?;
        (self.cache_prompt, self.read_ahead, self.asked_only) = (reuse.wanted(), reuse == Reuse::Ahead, reuse == Reuse::Asked);
        Ok(())
    }

    /// The request's tokens are picked on the host, where its penalties and its grammar apply.
    pub fn host_picked(&self) -> bool {
        crate::verified::gram_host_pick(self.penalties.active(), self.grammar.is_some())
    }

    /// The request's penalty ledger before its first token from `prompt_len` prompt tokens, of
    /// which the last are the reply's own when it resumes (`pen_carried`).
    pub fn pen_begin(&self, prompt_len: usize) -> crate::sampler_penalty::PenaltyState {
        crate::sampler_penalty::PenaltyState::resume(prompt_len, &self.pen_carried)
    }
}

impl Default for Qwen3GenParams {
    fn default() -> Self {
        Self {
            dfusion: None,
            max_new: 64,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 0,
            stop_on_eos: true,
            extra_eos_ids: Vec::new(),
            force_tokens: None,
            coupled: true,
            draft_trunc: true,
            sample_check: false,
            non_speculative: false,
            spec_k: None,
            force_draft_k: None,
            k0_plain: false,
            cache_prompt: true,
            read_ahead: false,
            asked_only: false,
            penalties: crate::sampler_penalty::Penalties::default(),
            pen_carried: Vec::new(),
            grammar: None,
            logprobs: None,
            ghost: None,
            insight: None,
            steer: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Qwen3GenReport {
    pub prompt_tokens: usize,
    pub generated_tokens: Vec<i32>,
    pub ttft_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub ms_per_step: f64,
    pub stopped_by_eos: bool,
    pub stopped_by_cancel: bool,
    /// Teacher-forced positions where the engine's greedy token differed from the forced one.
    pub forks: Vec<ForkRecord>,
    /// Sum of exact f64 negative log-likelihoods across teacher-forced positions (`0.0` when unset).
    pub teacher_nll_sum: f64,
    /// Number of teacher-forced positions included in `teacher_nll_sum`.
    pub teacher_nll_count: u64,
    /// Decode launches after the first token (`K = 0`: one per token).
    pub launches: u64,
    /// Decode tokens per launch (`K = 0`: 1.0).
    pub tokens_per_launch: f64,
    /// Decode method label, e.g. `K=0 BF16 greedy` or `dspine K=15 BF16 greedy`.
    pub method: String,
    /// Speculative runs: `P(draft i accepted | verified)` per draft position; empty at `K = 0`.
    pub accept_per_pos: Vec<f64>,
    /// Speculative runs: drafts verified over the request, and how many of them were accepted.
    pub drafted: u64,
    pub draft_accepted: u64,
    /// `sample_check`: rows sampled again on the host, and how many differed from the card.
    pub sample_check_rows: u64,
    pub sample_check_mismatches: u64,
    /// Host-sampled rows the parent drew from the card's top-64 shortlist, and rows it read in
    /// full (a request or row the shortlist cannot decide exactly). Qwen4 Direct only.
    pub shortlist_rows: u64,
    pub full_rows: u64,
    /// Part of `ttft_ms` spent loading or compiling recipes this request used for the first
    /// time in the process (a prefill tile length, a step family).
    pub ttft_recipe_ms: f64,
    /// Prompt rows taken over from the previous request (not prefilled); 0 = a cold prefill.
    /// `prefill_tok_s` counts the rows that were prefilled.
    pub reused_tokens: u64,
    /// Rows of the prompt that equal the prompt the engine held (0 without prefix reuse).
    pub prefix_common: u64,
    /// Where the reused rows came from, and what the host-RAM tier copied for this request
    /// (`None`: the engine has no host tier).
    pub host_tier: Option<host_tier::TierReport>,
    /// What prefix parking copied for this request (`None`: the engine parks nothing).
    pub park: Option<park_tier::ParkReport>,
}

/// Method label of a request decoded on the `K = 0` path, e.g. `K=0 FP8 T=0.70` or
/// `K=0 BF16 greedy penalised`.
fn k0_method_label(wprec: &str, params: &Qwen3GenParams) -> String {
    let base = if params.temperature > 0.0 {
        format!("K=0 {wprec} T={:.2}", params.temperature)
    } else {
        format!("K=0 {wprec} greedy")
    };
    match (params.penalties.active(), params.grammar.is_some()) {
        (false, false) => base,
        (true, false) => format!("{base} penalised"),
        (false, true) => format!("{base} constrained"),
        (true, true) => format!("{base} penalised constrained"),
    }
}

/// One greedy-vs-reference disagreement observed under teacher forcing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForkRecord {
    /// Index into the generated stream (0 = first generated token).
    pub pos: usize,
    pub engine_token: i32,
    pub forced_token: i32,
    /// BF16 logits of the two tokens at this position, widened to f32.
    pub engine_logit: f32,
    pub forced_logit: f32,
}

impl ForkRecord {
    /// The disagreement at `pos` between the engine's token and the forced one, from the BF16
    /// logit row both are indexed in.
    pub(crate) fn of(pos: usize, engine: i32, forced: i32, row: &[u16]) -> Result<Self, String> {
        let logit = |id: i32| {
            row.get(id as usize)
                .copied()
                .map(crate::fp8::bf16_to_f32)
                .ok_or("invalid forced or predicted ID")
        };
        Ok(Self {
            pos,
            engine_token: engine,
            forced_token: forced,
            engine_logit: logit(engine)?,
            forced_logit: logit(forced)?,
        })
    }
}

/// What a request's prefill left (`Qwen3Engine::run_prefill`).
pub(super) enum Prefilled {
    /// The first token is read out.
    First(PrefillFirst),
    /// The request was cancelled during its prefill (its report).
    Cancelled(Qwen3GenReport),
    /// A one-row prompt left to its first decode step.
    OneRow { gdn_parity: usize, ttft_recipe_ms: f64 },
}

/// Failure from [`Qwen3Engine::run_prefill`]: request-local host-pick errors (grammar mask or
/// conflicting `logit_bias`) fail only the offending lane once stream draining succeeds, whereas
/// device, DMA, and recipe errors end the lane session.
#[derive(Debug, Clone)]
pub(super) enum PrefillErr {
    RequestLocal(String),
    Device(String),
}

impl PrefillErr {
    pub(super) fn into_message(self) -> String {
        match self {
            Self::RequestLocal(msg) | Self::Device(msg) => msg,
        }
    }
}

impl From<String> for PrefillErr {
    fn from(msg: String) -> Self {
        Self::Device(msg)
    }
}

/// The end of a prefill that read out the first token.
pub(super) struct PrefillFirst {
    /// The token as the readout gave it (before any teacher forcing).
    pub first_tok: i32,
    pub first_logits_hbm: u64,
    pub ttft_ms: f64,
    pub prefill_tok_s: f64,
    pub ttft_recipe_ms: f64,
    /// Ping-pong buffer the recurrent state is in after the prefill.
    pub gdn_parity: usize,
    /// A sampled request with the on-card sampler.
    pub samp_on: bool,
}

/// What [`Qwen3Engine::prefill_start`] left: a prefill that already ended, or the tiles to run.
pub(super) enum PrefillStart {
    Done(Prefilled),
    Tiles(PrefillRun),
}

/// How much of a prompt one [`Qwen3Engine::prefill_advance`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrefillStep {
    /// Every tile left: the wavefront's, the super-tiles', then the single-tile loop's.
    Whole,
    /// [lanes] The wavefront's next pair of full tiles, or one tile where it takes none.
    Pair,
    /// [lanes] One tile of the single-tile loop.
    Tile,
}

/// A prompt's prefill between two pieces of it ([`Qwen3Engine::prefill_advance`]): where it
/// stands, and what a tile hands the next.
pub(super) struct PrefillRun {
    t_prefill: Instant,
    samp_on: bool,
    /// First-use recipe loads / compiles inside the time to first token.
    ttft_recipe_ms: f64,
    /// The row the prefill started at (the rows before it were taken over).
    resume: usize,
    /// Rows done.
    pos: usize,
    /// Ping-pong buffer the recurrent state is in.
    gdn_parity: usize,
    /// Rows of the last tile run, and the buffer of its output rows when the wavefront or a
    /// super-tile ran it.
    last_tile_len: u64,
    wave_final_x: Option<u64>,
    stopped_by_cancel: bool,
    /// [profile] index of the next prefill launch (`--profile-steps pA-B`).
    pf_launch: u64,
    vis_layout: Option<crate::vision::PromptLayout>,
    /// The wavefront may still take full tiles.
    wave_open: bool,
    /// [lanes] The prefill timers while another lane's work runs.
    timers: prefill::TileTimers,
    /// [lanes] The engine's prefill start count when this run's request state was last set.
    start_no: u64,
}

impl PrefillRun {
    /// Prompt tiles not run yet, of `tile` rows.
    pub(super) fn tiles_left(&self, prompt_len: usize, tile: u64) -> u64 {
        (prompt_len.saturating_sub(self.pos) as u64).div_ceil(tile.max(1))
    }
}

/// The report of a request cancelled during its prefill.
fn cancelled_report(prompt_tokens: usize, ttft_ms: f64) -> Qwen3GenReport {
    Qwen3GenReport {
        prompt_tokens,
        generated_tokens: Vec::new(),
        ttft_ms,
        prefill_tok_s: 0.0,
        decode_ms: 0.0,
        decode_tok_s: 0.0,
        ms_per_step: 0.0,
        stopped_by_eos: false,
        stopped_by_cancel: true,
        forks: Vec::new(),
        launches: 0,
        tokens_per_launch: 0.0,
        method: String::new(),
        accept_per_pos: Vec::new(),
        ..Qwen3GenReport::default()
    }
}

#[path = "qwen3_samp.rs"]
pub(crate) mod samp_rt;
// per-token log-probabilities (`Qwen3GenParams::logprobs`)
#[path = "qwen3_logprobs.rs"]
mod lp_rt;
// step taps: what the features on the NIC cores and the capture read of a decode step
#[path = "qwen3_insight.rs"]
mod ins_rt;

/// The step-tap description of a model this engine serves (`engine::insight::TapModel`): what
/// the features on the NIC cores and the capture read of its decode steps.
pub fn tap_model(spec: &ModelSpec, kv_dtype: crate::core::kv_cache::KvDtype) -> crate::engine::insight::TapModel {
    ins_rt::tap_model(spec, kv_dtype)
}
#[path = "spec.rs"]
pub mod spec;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod direct;
// [moe hook] routed-form prefill: the routed-experts recipe of a tile
#[path = "moe_rt.rs"]
mod moe_rt;
/// The weight store of a load: the checkpoint directory's safetensors, or a GGUF model's tensors
/// under the checkpoint names (`gguf::qwen35::open_store`). A GGUF model asked to draft with an
/// MTP head that it neither carries nor finds beside it (`verified::qgm_has_head`) is refused
/// here, before any device time.
pub(crate) fn open_weights(
    model: &std::path::Path,
    sc: Option<&spec::SpecConfig>,
    verbose: bool,
) -> Result<SafetensorsStore, String> {
    if !crate::gguf::looks_like_gguf(model) {
        return SafetensorsStore::open(model).map_err(|e| format!("open safetensors: {e}"));
    }
    let g = crate::gguf::Gguf::open(model).map_err(|e| format!("open GGUF: {e}"))?;
    if crate::gguf::qwen3::is_family(&g) {
        drop(g);
        if sc.is_some_and(|sc| matches!(sc.method, spec::SpecMethod::Mtp { .. })) {
            return Err(format!(
                "--spec mtp: {} is a dense qwen3 GGUF with no MTP block",
                model.display()
            ));
        }
        return crate::gguf::qwen3::open_store(model, verbose);
    }
    drop(g);
    let (store, head) = crate::gguf::qwen35::open_store(model, verbose)?;
    if sc.is_some_and(|sc| matches!(sc.method, spec::SpecMethod::Mtp { .. }))
        && !crate::verified::qgm_has_head(head)
    {
        return Err(format!(
            "--spec mtp: {} carries no MTP block and no matching mtp*.gguf file lies beside it",
            model.display()
        ));
    }
    Ok(store)
}

/// [lanes] The lanes a load of `cfg` serves: the lanes asked for when this engine and its drafter
/// have batched steps for them (the verified choice the server makes too), else one. A
/// calibration load (of the FP8 weights' activation sites, or of the K/V caches) has one lane.
/// (The drafters with batched speculative steps: DSpine, DFlash2 and an MTP chain, with the
/// checkpoint or the replay form of the verify rows.)
/// The load and the off-card cache build both ask here, so they plan for the same streams.
pub(crate) fn served_lanes(cfg: &Qwen3Config, spec: &ModelSpec) -> u64 {
    let lane_drafter = crate::engine::lane_drafter(
        cfg.spec.as_ref().map(|sc| sc.method.lane_kind()),
        crate::engine::lane_verify(&cfg.step, cfg.lanes),
    );
    let lanes_ok = crate::verified::ln_lanes_ok(
        crate::engine::lanes_supported(
            spec,
            crate::engine::MoeLanes {
                asked: cfg.moe_lanes,
                routed: cfg.moe_routed || spec.moe_routed,
                cached: cfg.moe_cache_mb > 0,
                cache_batches: crate::engine::moe_pack::tier_batches(
                    spec,
                    cfg.moe_cache_tier,
                    cfg.moe_cache_mb,
                ),
                ..crate::engine::MoeLanes::default()
            },
            lane_drafter,
        ),
        lane_drafter,
        cfg.fp8_calibrate || cfg.kv_calibrate,
    );
    crate::verified::ln_served_lanes(cfg.lanes, crate::engine::MAX_LANES, lanes_ok)
}

/// [moe] Name of the one region that holds the gate blocks of every spilled layer.
pub(crate) const MOE_GATE_REGION: &str = "moe_gate_region";

/// [moe] Where the routed experts past `--moe-cache-mb` are kept (`--moe-cache-tier`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoeCacheTier {
    /// The first that the cap and the checkpoint allow: hot, packed slots, slots.
    #[default]
    Auto,
    /// Packed on the card (FP8 codes), with hot slots that keep experts expanded between passes
    /// where the cap has room for them.
    Hot,
    /// Packed on the card (FP8 codes, expanded per pass): refused when they do not fit.
    Packed,
    /// FP8 codes in HBM slots, every expert's codes in host memory.
    PackedSlots,
    /// BF16 experts in HBM slots, every expert in host memory.
    Slots,
}

impl std::str::FromStr for MoeCacheTier {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "hot" => Ok(Self::Hot),
            "packed" => Ok(Self::Packed),
            "packed-slots" => Ok(Self::PackedSlots),
            "slots" => Ok(Self::Slots),
            _ => Err(format!("invalid --moe-cache-tier '{s}' (auto, hot, packed, packed-slots or slots)")),
        }
    }
}

/// [moe] How a load keeps its routed experts under `--moe-cache-mb` (`engine/moe_pack.rs`): an
/// empty plan when no cap is set or every expert fits under it. The plan depends on the flags
/// and the model alone (not on the host's free memory), so the off-card cache build makes the
/// same graphs; the host memory is admitted when the load maps the store.
fn moe_cache_plan(
    cfg: &Qwen3Config,
    spec: &ModelSpec,
    n_lanes: usize,
) -> Result<crate::engine::moe_pack::CachePlan, String> {
    if cfg.moe_cache_mb == 0 || spec.autoround.is_some() {
        return Ok(Default::default());
    }
    if !(spec.is_moe() && spec.moe_routed) {
        return Err("--moe-cache-mb caps the routed form's expert tensors: give --moe-form routed".into());
    }
    // the widest pass of a trunk layer: one row, or a verify launch of the widest draft
    let rows = cfg
        .spec
        .as_ref()
        .map_or(1, |sc| sc.draft_k.iter().copied().max().unwrap_or(0) + 1);
    crate::engine::moe_pack::CachePlan::new(cfg, spec, rows, n_lanes)
}

/// [moe] Verified mixed-precision AutoRound plan (`engine/moe_autoround.rs`) when the checkpoint
/// declares AutoRound/GPTQ sub-4-bit routed experts. Respects `--moe-cache-mb` as the HBM budget
/// cap (using leftover room for hot BF16 expert slots when `--moe-cache-tier` is `auto` or `hot`).
fn moe_autoround_plan(
    cfg: &Qwen3Config,
    spec: &ModelSpec,
    n_lanes: usize,
) -> Result<Option<crate::engine::moe_autoround::ArPlan>, String> {
    if spec.autoround.is_none() || !spec.is_moe() {
        return Ok(None);
    }
    if !spec.moe_routed {
        return Err("AutoRound mixed-precision MoE experts require routed form".into());
    }
    let rows = cfg
        .spec
        .as_ref()
        .map_or(1, |sc| sc.draft_k.iter().copied().max().unwrap_or(0) + 1);
    let pass_rows = crate::verified::mp_batched_pass(n_lanes as u64, rows)
        .ok_or_else(|| "moe autoround: batched pass rows overflow".to_string())?;
    let budget = cfg.moe_cache_mb.saturating_mul(1 << 20);
    let allow_hot = cfg.moe_cache_mb > 0
        && matches!(cfg.moe_cache_tier, MoeCacheTier::Auto | MoeCacheTier::Hot);
    crate::engine::moe_autoround::ArPlan::build(spec, budget, pass_rows, allow_hot)
}

// [moe hook] recipe pre-compilation without the card
#[path = "qwen3_build_cache.rs"]
mod build_cache_rt;
pub use build_cache_rt::build_cache;
// [step] device-trace windows of the decode loops
#[path = "qwen3_halfprobe.rs"]
mod halfprobe;
#[path = "qwen3_prof.rs"]
mod prof_rt;
// [prefill] two tiles in flight
#[path = "qwen3_wave.rs"]
mod wave_rt;
// [step] enqueue-ahead greedy K=0 decode (token fed back on the card)
#[path = "qwen3_k0pipe.rs"]
mod k0pipe;
// [lanes] several requests at once, batched steps (`--parallel`)
#[path = "qwen3_lanes.rs"]
pub mod lanes_rt;

/// Required kernel ELFs for plain Qwen3 (`DH=128, NKV=8, GQ=4`).
const QWEN3_G8Q4_ELFS: &[&str] = &[
    "GAUDIUM_A128PREP_G8Q4_ELF",
    "GAUDIUM_A128POST_G8Q4_ELF",
    "GAUDIUM_A128COMB_ELF",
    "GAUDIUM_ASOFTC_ELF",
    "GAUDIUM_ANORMP_ELF",
];

/// Required kernel ELFs for hybrid Qwen3.5/3.8 dense (`DH=256, NKV=4, GQ=6, HK=16, HV=48`).
const QWEN35_27B_ELFS: &[&str] = &[
    "GAUDIUM_APREP_ELF",
    "GAUDIUM_APOSTF_ELF",
    "GAUDIUM_APOSTF_FP8_ELF",
    "GAUDIUM_ACOMB_ELF",
    "GAUDIUM_ASOFTC_ELF",
    "GAUDIUM_ANORM_ELF",
    "GAUDIUM_ANORM_FP8_ELF",
    "GAUDIUM_ANORM_FP8Y_ELF",
    "GAUDIUM_PREPS_ELF",
    "GAUDIUM_PREPSD_ELF",
    "GAUDIUM_GATE_ELF",
    "GAUDIUM_GDNS_ELF",
    "GAUDIUM_POST_ELF",
    "GAUDIUM_POSTD_ELF",
    "GAUDIUM_POSTD_FP8_ELF",
];

// ============================================================================
// Pure Graph Builders (host-testable without HPU hardware)
// ============================================================================

/// Helper: plain `Qwen3RMSNorm` (`!norm_plus1`) or zero-centered (`norm_plus1`) using Synapse built-ins.
fn add_rmsnorm(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    w_name: &str,
    y_name: &str,
    t: u64,
) -> TensorId {
    let hid = spec.hidden;
    let eps = spec.rms_eps as f32;
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[hid]);
    let y_persist = !gb.fp8_weights() || spec.is_moe() || y_name == "h_final";
    let y = if y_persist {
        gb.add_persistent_tensor(y_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(y_name, SynDataType::Bf16, &[hid, t])
    };
    let ir = gb.add_intermediate(format!("{y_name}_ir"), SynDataType::Float, &[1, t]);
    if spec.norm_plus1 {
        gb.op_rms_norm_bf16(format!("{y_name}_norm"), x, w, y, ir, eps, true);
    } else {
        let ones = gb.get_or_add_persistent_tensor("norm_ones", SynDataType::Bf16, &[hid]);
        let yn = gb.add_intermediate(format!("{y_name}_n"), SynDataType::Bf16, &[hid, t]);
        gb.op_rms_norm_bf16(format!("{y_name}_norm"), x, ones, yn, ir, eps, false);
        let w2 = gb.add_intermediate(format!("{y_name}_w2"), SynDataType::Bf16, &[hid, 1]);
        gb.op_reshape(format!("{y_name}_wrs"), w, w2);
        gb.op_mult_bf16(format!("{y_name}_wmul"), yn, w2, y);
    }
    y
}

/// Helper: fused residual add + RMSNorm (`gaudium_fused_add_norm`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_fused_add_norm(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    a: TensorId,
    b: TensorId,
    w_name: &str,
    sum_name: &str,
    y_name: &str,
    t: u64,
) -> (TensorId, TensorId) {
    add_fused_add_norm_as(gb, spec, a, b, w_name, sum_name, y_name, t, true, true)
}

#[allow(clippy::too_many_arguments)]
fn add_fused_add_norm_as(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    a: TensorId,
    b: TensorId,
    w_name: &str,
    sum_name: &str,
    y_name: &str,
    t: u64,
    sum_persist: bool,
    y_persist: bool,
) -> (TensorId, TensorId) {
    let hid = spec.hidden;
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[hid]);
    let sum = if sum_persist {
        gb.add_persistent_tensor(sum_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(sum_name, SynDataType::Bf16, &[hid, t])
    };
    let y = if y_persist {
        gb.add_persistent_tensor(y_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(y_name, SynDataType::Bf16, &[hid, t])
    };
    let params = if spec.norm_plus1 {
        u32_params(&[t as u32])
    } else {
        u32_params(&[t as u32, 1u32])
    };
    gb.add_node(
        "gaudium_fused_add_norm",
        format!("{sum_name}_an"),
        &[a, b, w],
        &[sum, y],
        &params,
    );
    (sum, y)
}

/// Plans `gaudium_fused_add_norm_fp8` (unfused, 2-output FP8-only, or 3-output BF16+FP8).
pub(crate) fn plan_fp8_add_norm(
    gb: &GraphBuilder,
    spec: &ModelSpec,
    fused_anorm: bool,
    consumer_fp8: bool,
    needs_bf16_y: bool,
) -> crate::verified::Fp8AddNormPlan {
    crate::verified::fp8_add_norm_plan(
        gb.fp8_weights(),
        consumer_fp8,
        needs_bf16_y,
        fused_anorm && !spec.is_moe(),
        spec.norm_plus1,
        true,
        spec.hidden,
        256,
        6144,
    )
}

/// Whether the graph + model support `gaudium_gdn_post_fp8` (default 27B GDN shape, SiLU gate, FP8).
pub(crate) fn can_fuse_gdn_post_fp8(
    gb: &GraphBuilder,
    spec: &ModelSpec,
    spfx: &str,
    wpfx: &str,
) -> bool {
    let consumer_fp8 =
        spfx == wpfx && super::fp8_graph::is_fp8_matrix(&format!("{wpfx}W_o"));
    crate::verified::fp8_gdn_post_eligible(
        gb.fp8_weights(),
        consumer_fp8,
        spec.family == ModelFamily::Qwen35Dense && !spec.is_moe(),
        spec.gdn_k_heads,
        spec.gdn_v_heads,
        spec.gdn_k_dim,
        spec.gdn_v_dim,
        16,
        48,
        128,
        128,
        2,
    )
}

/// Whether the graph + model support `gaudium_attn_post_f32_fp8` (default 27B attention shape, FP8).
pub(crate) fn can_fuse_attn_post_fp8(
    gb: &GraphBuilder,
    spec: &ModelSpec,
    slot_count: usize,
    spfx: &str,
    wpfx: &str,
) -> bool {
    let consumer_fp8 = slot_count == 1
        && spfx == wpfx
        && super::fp8_graph::is_fp8_matrix(&format!("{wpfx}W_o"));
    crate::verified::fp8_attn_post_eligible(
        gb.fp8_weights(),
        consumer_fp8,
        !spec.is_moe(),
        spec.head_dim,
        spec.n_kv_heads,
        spec.n_heads,
        256,
        4,
        24,
    )
}

/// Fused residual add + RMSNorm + FP8 activation cast.
/// When `write_y` is true, writes both BF16 `y_site` (for BF16 consumers such as `W_ba`) and
/// FP8 `{y_site}_xq`, returning `(sum, y)`. When false, writes only `(sum, {y_site}_xq)` and
/// returns `(sum, y_xq)`.
#[allow(clippy::too_many_arguments)]
fn add_fused_add_norm_fp8(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    res: TensorId,
    w_name: &str,
    sum_name: &str,
    y_site: &str,
    t: u64,
    sum_persist: bool,
    write_y: bool,
) -> (TensorId, TensorId) {
    let hid = spec.hidden;
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[hid]);
    let cs = gb.get_or_add_persistent_tensor(format!("{y_site}_cs"), SynDataType::Float, &[1]);
    let sum = if sum_persist {
        gb.add_persistent_tensor(sum_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(sum_name, SynDataType::Bf16, &[hid, t])
    };
    let y_xq = gb.add_intermediate(format!("{y_site}_xq"), SynDataType::Fp8_143, &[hid, t]);
    let params = u32_params(&[t as u32]);
    if write_y {
        let y = gb.add_intermediate(y_site, SynDataType::Bf16, &[hid, t]);
        gb.add_node(
            "gaudium_fused_add_norm_fp8",
            format!("{sum_name}_an"),
            &[x, res, w, cs],
            &[sum, y, y_xq],
            &params,
        );
        (sum, y)
    } else {
        gb.add_node(
            "gaudium_fused_add_norm_fp8",
            format!("{sum_name}_an"),
            &[x, res, w, cs],
            &[sum, y_xq],
            &params,
        );
        (sum, y_xq)
    }
}

/// Helper: BF16 linear projection `y {N, T} = W {K, N}^T . x {K, T}`.
pub(crate) fn add_linear_bf16(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
) -> TensorId {
    add_linear_bf16_as(gb, x, w_name, k, n, t, y_name, true)
}

/// Helper: BF16/FP8 linear projection whose output is a compiler-placed intermediate tensor.
pub(crate) fn add_linear_bf16_interm(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
) -> TensorId {
    add_linear_bf16_as(gb, x, w_name, k, n, t, y_name, false)
}

#[allow(clippy::too_many_arguments)]
fn add_linear_bf16_as(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
    y_persistent: bool,
) -> TensorId {
    // [fp8 hook] the quantisable matrices of an FP8 graph: site cast + fp8_gemm (same names)
    if gb.fp8_matrix(w_name) {
        return if y_persistent {
            crate::engine::fp8_graph::add_linear_fp8(gb, x, w_name, k, n, t, y_name)
        } else {
            crate::engine::fp8_graph::add_linear_fp8_interm(gb, x, w_name, k, n, t, y_name)
        };
    }
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[k, n]);
    let y = if y_persistent {
        gb.add_persistent_tensor(y_name, SynDataType::Bf16, &[n, t])
    } else {
        gb.add_intermediate(y_name, SynDataType::Bf16, &[n, t])
    };
    gb.op_gemm(format!("{y_name}_gemm"), x, w, y, false, true);
    y
}

/// Shared post-attention residual + norm + SwiGLU MLP + tail residual (+ optional fused next norm).
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_post_and_mlp(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    attn: TensorId,
    lpfx: &str,
    t: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let keep_moe = spec.is_moe();
    let fp8 = gb.fp8_weights();
    gb.set_fp8_weights(fp8 && !spec.mlp_in_bf16(lpfx));
    let keep_cal = !gb.fp8_weights();
    let h2_consumer_fp8 = super::fp8_graph::is_fp8_matrix(&format!("{lpfx}W_gate"))
        && super::fp8_graph::is_fp8_matrix(&format!("{lpfx}W_up"));
    let h2_plan = plan_fp8_add_norm(gb, spec, fused_anorm, h2_consumer_fp8, spec.is_moe());

    let (x2, h2) = if crate::verified::fp8_anorm_is_fused(h2_plan) {
        add_fused_add_norm_fp8(
            gb,
            spec,
            x,
            attn,
            &format!("{lpfx}w_post"),
            &format!("{lpfx}x2"),
            &format!("{lpfx}h2"),
            t,
            false,
            crate::verified::fp8_anorm_writes_y(h2_plan),
        )
    } else if fused_anorm {
        add_fused_add_norm_as(
            gb,
            spec,
            x,
            attn,
            &format!("{lpfx}w_post"),
            &format!("{lpfx}x2"),
            &format!("{lpfx}h2"),
            t,
            keep_moe,
            keep_moe || keep_cal,
        )
    } else {
        let x2 = if keep_moe {
            gb.add_persistent_tensor(format!("{lpfx}x2"), SynDataType::Bf16, &[hid, t])
        } else {
            gb.add_intermediate(format!("{lpfx}x2"), SynDataType::Bf16, &[hid, t])
        };
        gb.op_add_bf16(format!("{lpfx}x2_add"), x, attn, x2);
        let h2 = add_rmsnorm(
            gb,
            spec,
            x2,
            &format!("{lpfx}w_post"),
            &format!("{lpfx}h2"),
            t,
        );
        (x2, h2)
    };
    gb.set_fp8_weights(fp8);

    append_mlp_body(gb, spec, x2, h2, lpfx, t, fused_anorm, wnext_norm)
}

/// Residual add `x + delta` fused with the next layer's (or final) RMSNorm, skipping the MLP/MoE
/// sub-block (used by `LayerSkipMode::LsAttnOnly` in layer-skip self-drafting).
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_residual_next_norm(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    delta: TensorId,
    lpfx: &str,
    t: u64,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let keep_cal = !gb.fp8_weights();
    if let Some((next_w, next_h)) = wnext_norm {
        let (next_consumer_fp8, next_needs_bf16_y) =
            match super::fp8_graph::split_layer_name(next_h) {
                Some((Some(l), "h")) => {
                    if spec.is_full_attention_layer(l) {
                        (
                            super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_qg"))
                                && super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_k"))
                                && super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_v")),
                            false,
                        )
                    } else {
                        (
                            super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_qkvz")),
                            true,
                        )
                    }
                }
                _ => (false, true),
            };
        let next_plan = plan_fp8_add_norm(gb, spec, true, next_consumer_fp8, next_needs_bf16_y);
        if crate::verified::fp8_anorm_is_fused(next_plan) {
            let (out, h_next) = add_fused_add_norm_fp8(
                gb,
                spec,
                x,
                delta,
                next_w,
                &format!("{lpfx}out"),
                next_h,
                t,
                true,
                crate::verified::fp8_anorm_writes_y(next_plan),
            );
            return (out, Some(h_next));
        }
        let (out, h_next) = add_fused_add_norm_as(
            gb,
            spec,
            x,
            delta,
            next_w,
            &format!("{lpfx}out"),
            next_h,
            t,
            true,
            keep_cal || next_h == "h_final",
        );
        return (out, Some(h_next));
    }
    let out = gb.add_persistent_tensor(format!("{lpfx}out"), SynDataType::Bf16, &[spec.hidden, t]);
    gb.op_add_bf16(format!("{lpfx}out_add"), x, delta, out);
    (out, None)
}

/// SwiGLU MLP (dense or MoE) + tail residual (+ optional fused next norm), starting from `(x2, h2)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_mlp_body(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x2: TensorId,
    h2: TensorId,
    lpfx: &str,
    t: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let inter = spec.intermediate;
    // [moe hook] router + dense-masked wide MLP + layer tail replace the dense SwiGLU MLP
    if spec.is_moe() {
        return crate::engine::moe::append_moe_mlp(
            gb,
            spec,
            x2,
            h2,
            lpfx,
            t,
            fused_anorm,
            wnext_norm,
        );
    }

    // the next layer's norm below is in the precision of its own reader
    let fp8 = gb.fp8_weights();
    gb.set_fp8_weights(fp8 && !spec.mlp_in_bf16(lpfx));
    let keep_cal = !gb.fp8_weights();
    let gate = add_linear_bf16_interm(
        gb,
        h2,
        &format!("{lpfx}W_gate"),
        hid,
        inter,
        t,
        &format!("{lpfx}gate"),
    );
    let up = add_linear_bf16_interm(
        gb,
        h2,
        &format!("{lpfx}W_up"),
        hid,
        inter,
        t,
        &format!("{lpfx}up"),
    );
    let act = gb.add_intermediate(format!("{lpfx}act"), SynDataType::Bf16, &[inter, t]);
    gb.op_silu_bf16(format!("{lpfx}silu"), gate, act);
    let m = if keep_cal {
        gb.add_persistent_tensor(format!("{lpfx}m"), SynDataType::Bf16, &[inter, t])
    } else {
        gb.add_intermediate(format!("{lpfx}m"), SynDataType::Bf16, &[inter, t])
    };
    gb.op_mult_bf16(format!("{lpfx}mul"), act, up, m);

    let mo = add_linear_bf16_interm(
        gb,
        m,
        &format!("{lpfx}W_down"),
        inter,
        hid,
        t,
        &format!("{lpfx}mo"),
    );
    gb.set_fp8_weights(fp8);
    // DeepStack: the rows of an image are added to the layer's result, so they join its last addend
    let mo = match gb.take_deep_rows() {
        Some(name) => {
            let rows = gb.add_persistent_tensor(name, SynDataType::Bf16, &[hid, t]);
            let sum = gb.add_intermediate(format!("{lpfx}mo_deep"), SynDataType::Bf16, &[hid, t]);
            gb.op_add_bf16(format!("{lpfx}deep_add"), mo, rows, sum);
            sum
        }
        None => mo,
    };

    if let Some((next_w, next_h)) = wnext_norm {
        let (next_consumer_fp8, next_needs_bf16_y) =
            match super::fp8_graph::split_layer_name(next_h) {
                Some((Some(l), "h")) => {
                    if spec.is_full_attention_layer(l) {
                        (
                            super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_qg"))
                                && super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_k"))
                                && super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_v")),
                            false,
                        )
                    } else {
                        (
                            super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_qkvz")),
                            true,
                        )
                    }
                }
                _ => (false, true),
            };
        let next_plan =
            plan_fp8_add_norm(gb, spec, fused_anorm, next_consumer_fp8, next_needs_bf16_y);
        if crate::verified::fp8_anorm_is_fused(next_plan) {
            let (out, h_next) = add_fused_add_norm_fp8(
                gb,
                spec,
                x2,
                mo,
                next_w,
                &format!("{lpfx}out"),
                next_h,
                t,
                true,
                crate::verified::fp8_anorm_writes_y(next_plan),
            );
            return (out, Some(h_next));
        }
    }

    if fused_anorm {
        if let Some((next_w, next_h)) = wnext_norm {
            // `out` stays persistent for step taps (`L<l>_out`) and drafter taps; `h_final` stays
            // persistent for MTP chain consumers (`mtp::build_chain_step_graph_kd`, `head_scratch`),
            // while intermediate layers' `h_next` can be compiler-placed in FP8.
            let (out, h_next) = add_fused_add_norm_as(
                gb,
                spec,
                x2,
                mo,
                next_w,
                &format!("{lpfx}out"),
                next_h,
                t,
                true,
                keep_cal || next_h == "h_final",
            );
            return (out, Some(h_next));
        }
    }
    let out = gb.add_persistent_tensor(format!("{lpfx}out"), SynDataType::Bf16, &[hid, t]);
    gb.op_add_bf16(format!("{lpfx}out_add"), x2, mo, out);
    (out, None)
}

/// Appends one full-attention layer (`DH = 128` plain Qwen3 OR `DH = 256` gated Qwen3.5/3.8).
#[allow(clippy::too_many_arguments)]
fn append_attn_layer(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    lpfx: &str,
    t: u64,
    nch: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let nh = spec.n_heads;
    let dh = spec.head_dim;
    gb.set_fp8_weights(spec.fp8_weights); // [fp8 hook]
    let (qg, k, v) = append_attn_proj(gb, spec, x, h_pre, lpfx, t);
    let core = append_attn_core(gb, spec, qg, k, v, cursor, rope_c, rope_s, lpfx, lpfx, t, nch);
    let attn = add_linear_bf16_interm(
        gb,
        core,
        &format!("{lpfx}W_o"),
        nh * dh,
        hid,
        t,
        &format!("{lpfx}attn"),
    );

    append_post_and_mlp(gb, spec, x, attn, lpfx, t, fused_anorm, wnext_norm)
}

/// The input norm (unless fused into the previous layer: `h_pre`) and the q / K / V projections
/// of a full-attention layer over `t` rows: `(qg {qg_dim, t}, k {kv_dim, t}, v {kv_dim, t})`.
pub(crate) fn append_attn_proj(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    lpfx: &str,
    t: u64,
) -> (TensorId, TensorId, TensorId) {
    let hid = spec.hidden;
    let qg_dim = spec.qg_dim();
    let kvd = spec.kv_dim();
    let h = match h_pre {
        Some(h_in) => h_in,
        None => add_rmsnorm(gb, spec, x, &format!("{lpfx}w_in"), &format!("{lpfx}h"), t),
    };

    let qg = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_qg"),
        hid,
        qg_dim,
        t,
        &format!("{lpfx}qg"),
    );
    let k = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_k"),
        hid,
        kvd,
        t,
        &format!("{lpfx}k"),
    );
    let v = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_v"),
        hid,
        kvd,
        t,
        &format!("{lpfx}v"),
    );
    (qg, k, v)
}

/// The attention core of a full-attention layer over `t` rows at `cursor`: q / K / V preparation
/// (K and V written into the cache), the chunked scores over `nch` chunks, softmax, PV, the
/// combine of the chunk partials and the output gate -> `core {nh * dh, t}`. `wpfx` names the
/// layer's weights; `spfx` the core's own tensors and nodes (the cache among them): the layer's
/// prefix for one stream, one prefix per lane in a batched step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_attn_core(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    qg: TensorId,
    k: TensorId,
    v: TensorId,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
    nch: u64,
) -> TensorId {
    let slot = AttnSlot {
        qg,
        k,
        v,
        cursor,
        rope_c,
        rope_s,
        spfx: spfx.to_string(),
        t,
    };
    append_attn_core_slots(gb, spec, &[slot], wpfx, nch)
        .pop()
        .expect("one slot")
}

/// One slot of [`append_attn_core_slots`]: its rows' projections, its cursor, its decoder RoPE
/// tables, the prefix of its tensors (its lane's caches among them) and its row count.
pub(crate) struct AttnSlot {
    pub qg: TensorId,
    pub k: TensorId,
    pub v: TensorId,
    pub cursor: TensorId,
    pub rope_c: TensorId,
    pub rope_s: TensorId,
    pub spfx: String,
    pub t: u64,
}

/// The attention cores of several slots of one layer, each on its own rows, cursor and caches
/// (the kernels of [`append_attn_core`]), emitted stage by stage across the slots (every slot's
/// prep, then every slot's scores, softmax, PV, combine and gate) so that one slot's matrix
/// stage can run beside another's vector stage. One slot is [`append_attn_core`]'s graph.
/// Returns each slot's `core {nh * dh, t}`.
pub(crate) fn append_attn_core_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    slots: &[AttnSlot],
    wpfx: &str,
    nch: u64,
) -> Vec<TensorId> {
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = nh / nkv;
    let b = nkv * nch;

    let g_aprep = if dh == 128 {
        "gaudium_attn128_prep"
    } else {
        "gaudium_attn_prep"
    };
    let g_acomb = if dh == 128 {
        "gaudium_attn128_combine"
    } else {
        "gaudium_attn_combine"
    };
    let g_apost = if dh == 128 {
        "gaudium_attn128_post"
    } else {
        "gaudium_attn_post_f32"
    };

    let qn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}qn_w"), SynDataType::Float, &[dh]);
    let kn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}kn_w"), SynDataType::Float, &[dh]);
    // [kv8] the cache dtype of this layer (q block, caches and P) and its scale table (the
    // layer's, shared by every slot)
    let kv = kv8::AttnKv::of(gb, spec, wpfx);
    let g_acomb = kv.combine_guid(g_acomb);
    let mut st: Vec<(TensorId, TensorId, TensorId, Option<TensorId>)> =
        Vec::with_capacity(slots.len());
    for sl in slots {
        let (spfx, r) = (&sl.spfx, gq * sl.t);
        let qb = gb.add_persistent_tensor(format!("{spfx}qb"), kv.dt, &[dh, r, b]);
        let kcache =
            gb.add_persistent_tensor(format!("{spfx}kcache"), kv.dt, &[dh, KV_CHUNK, b]);
        let vcache = gb.add_persistent_tensor(
            format!("{spfx}vcache"),
            kv.v_dt,
            &[kv.v_dim0(dh), KV_CHUNK, b],
        );
        // The prep kernel writes the rows of this step; the earlier rows are the context. The
        // graph compiler takes the buffer of a persistent tensor a node writes as free until
        // that node runs, and would place the scores and probabilities of an earlier layer
        // there (the intermediates declared below): the caches are kept tensors, so the graph
        // compiles with that reuse off (`gc_reuse_off`).
        gb.mark_kept(kcache);
        gb.mark_kept(vcache);
        let vscale = if kv.is_k8v4() {
            let vs = gb.add_persistent_tensor(
                format!("{spfx}vscale"),
                SynDataType::Bf16,
                &[kv.v_scale_dim0(dh), KV_CHUNK, b],
            );
            gb.mark_kept(vs);
            Some(vs)
        } else {
            None
        };
        let prep_params = u32_params(&[0u32]); // coff = 0
        let mut prep_outs = vec![qb, kcache, vcache];
        if let Some(vs) = vscale {
            prep_outs.push(vs);
        }
        gb.add_node(
            g_aprep,
            format!("{spfx}attn_prep"),
            &kv.inputs(&[sl.qg, sl.k, sl.v, qn_w, kn_w, sl.rope_c, sl.rope_s, sl.cursor]),
            &prep_outs,
            &prep_params,
        );
        st.push((qb, kcache, vcache, vscale));
    }

    // Split long contexts into chunk groups so MME (qk/pv) of one group overlaps TPC (softmax)
    // of another, and run the fastexp + pipelined softmax build (bit-identical EXPD).
    // Opt-in half-width core (`GAUDIUM_VERIFY_S16=1`, BF16 caches only via `kv_half_core_taken`):
    // BF16 scores + 128-lane EXP16 with interleaved P (no vnat on vcache).
    let s16_asked = std::env::var("GAUDIUM_VERIFY_S16").is_ok_and(|v| v == "1");
    let s16 = crate::verified::kv_half_core_taken(s16_asked, kv8::cache_dtype(spec, wpfx));
    let sdt = if s16 {
        SynDataType::Bf16
    } else {
        SynDataType::Float
    };
    let mut q_src_s: Vec<TensorId> = Vec::with_capacity(slots.len());
    for (sl, &(qb, _, _, _)) in slots.iter().zip(&st) {
        if s16 {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let qs = gb.add_intermediate(format!("{spfx}qs16"), SynDataType::Bf16, &[dh, r, b]);
            gb.add_node("gaudium_attn_qs16", format!("{spfx}qs16"), &[qb], &[qs], &[]);
            q_src_s.push(qs);
        } else {
            q_src_s.push(qb);
        }
    }
    const ATTN_CORE_GROUPS: u64 = 16;
    const ATTN_CORE_MIN_SPLIT_NCH: u64 = 4;
    let max_groups = if nch < ATTN_CORE_MIN_SPLIT_NCH {
        1
    } else {
        ATTN_CORE_GROUPS
    };
    let gsz = prefill::chunk_groups(nch, max_groups);
    let mut cores = Vec::with_capacity(slots.len());
    if gsz.len() <= 1 {
        let mut scores_s = Vec::with_capacity(slots.len());
        for ((sl, &qsrc), &(_, kcache, _, _)) in slots.iter().zip(&q_src_s).zip(&st) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let scores = gb.add_intermediate(format!("{spfx}scores"), sdt, &[KV_CHUNK, r, b]);
            gb.op_batch_gemm(format!("{spfx}qk"), qsrc, kcache, scores, false, true);
            scores_s.push(scores);
        }

        let mut pm_s = Vec::with_capacity(slots.len());
        for (sl, &scores) in slots.iter().zip(&scores_s) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let pm = gb.add_intermediate(format!("{spfx}P"), kv.p_dt, &[KV_CHUNK, r, b]);
            let stats =
                gb.add_intermediate(format!("{spfx}stats"), SynDataType::Float, &[64, 2, r, b]);
            if s16 {
                let sm_params = u32_params(&[sl.t as u32, nch as u32, 0u32, 0u32, 1u32]);
                gb.add_node(
                    "gaudium_attn_softmax16",
                    format!("{spfx}softmax"),
                    &[scores, sl.cursor],
                    &[pm, stats],
                    &sm_params,
                );
            } else {
                let sm_params = u32_params(&[sl.t as u32, nch as u32, 0u32, 0u32, 1u32, 0u32]);
                gb.add_node(
                    "gaudium_attn_softmax_chunk",
                    format!("{spfx}softmax"),
                    &kv.inputs(&[scores, sl.cursor]),
                    &[pm, stats],
                    &sm_params,
                );
            }
            pm_s.push((pm, stats));
        }

        let mut part_s = Vec::with_capacity(slots.len());
        for ((sl, &(_, _, vcache, vscale)), &(pm, _)) in slots.iter().zip(&st).zip(&pm_s) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let v_for_pv = if let Some(vs) = vscale {
                let vtmp =
                    gb.add_intermediate(format!("{spfx}v4dq"), SynDataType::Bf16, &[dh, KV_CHUNK, b]);
                gb.add_node(
                    "gaudium_attn_v4dq",
                    format!("{spfx}v4dq"),
                    &[vcache, vs],
                    &[vtmp],
                    &[],
                );
                vtmp
            } else {
                vcache
            };
            let ao_part =
                gb.add_intermediate(format!("{spfx}ao_part"), SynDataType::Float, &[dh, r, b]);
            gb.op_batch_gemm(format!("{spfx}pv"), pm, v_for_pv, ao_part, false, false);
            part_s.push(ao_part);
        }

        let mut ao_s = Vec::with_capacity(slots.len());
        for ((sl, &ao_part), &(_, stats)) in slots.iter().zip(&part_s).zip(&pm_s) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let ao = gb.add_intermediate(format!("{spfx}ao"), SynDataType::Float, &[dh, r, nkv]);
            let comb_params = u32_params(&[nch as u32, 1u32]);
            gb.add_node(
                g_acomb,
                format!("{spfx}combine"),
                &[ao_part, stats],
                &[ao],
                &comb_params,
            );
            ao_s.push(ao);
        }

        for (sl, &ao) in slots.iter().zip(&ao_s) {
            let spfx = &sl.spfx;
            if can_fuse_attn_post_fp8(gb, spec, slots.len(), spfx, wpfx) {
                let cs = gb.get_or_add_persistent_tensor(
                    format!("{wpfx}core_cs"),
                    SynDataType::Float,
                    &[1],
                );
                let core_xq = gb.add_intermediate(
                    format!("{spfx}core_xq"),
                    SynDataType::Fp8_143,
                    &[nh * dh, sl.t],
                );
                gb.add_node(
                    "gaudium_attn_post_f32_fp8",
                    format!("{spfx}attn_post"),
                    &[ao, sl.qg, cs],
                    &[core_xq],
                    &[],
                );
                cores.push(core_xq);
            } else {
                let core = if gb.fp8_weights() {
                    gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, sl.t])
                } else {
                    gb.add_persistent_tensor(
                        format!("{spfx}core"),
                        SynDataType::Bf16,
                        &[nh * dh, sl.t],
                    )
                };
                gb.add_node(g_apost, format!("{spfx}attn_post"), &[ao, sl.qg], &[core], &[]);
                cores.push(core);
            }
        }
    } else {
        let mut ao_s = Vec::with_capacity(slots.len());
        for ((sl, &qsrc), &(_, kcache, vcache, vscale)) in slots.iter().zip(&q_src_s).zip(&st) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let qv = prefill::group_views(gb, qsrc, &format!("{spfx}qb"), kv.dt, dh, r, nkv, &gsz);
            let kvw = prefill::group_views(
                gb,
                kcache,
                &format!("{spfx}kc"),
                kv.dt,
                dh,
                KV_CHUNK,
                nkv,
                &gsz,
            );
            let vv = prefill::group_views(
                gb,
                vcache,
                &format!("{spfx}vc"),
                kv.v_dt,
                kv.v_dim0(dh),
                KV_CHUNK,
                nkv,
                &gsz,
            );
            let vsv = vscale.map(|vs| {
                prefill::group_views(
                    gb,
                    vs,
                    &format!("{spfx}vs"),
                    SynDataType::Bf16,
                    kv.v_scale_dim0(dh),
                    KV_CHUNK,
                    nkv,
                    &gsz,
                )
            });
            let mut aops = Vec::with_capacity(gsz.len());
            let mut sts = Vec::with_capacity(gsz.len());
            for (g, &n) in gsz.iter().enumerate() {
                let gp = format!("{spfx}g{g}_");
                let bg = nkv * n;
                let base_u64 = crate::verified::attn_group_token_base(
                    nch,
                    max_groups,
                    g as u64,
                    KV_CHUNK,
                );
                let base = u32::try_from(base_u64)
                    .expect("attn_group_token_base exceeds u32::MAX");
                let sc = gb.add_intermediate(format!("{gp}scores"), sdt, &[KV_CHUNK, r, bg]);
                gb.op_batch_gemm(format!("{gp}qk"), qv[g], kvw[g], sc, false, true);
                let pg = gb.add_intermediate(format!("{gp}P"), kv.p_dt, &[KV_CHUNK, r, bg]);
                let stg = gb.add_intermediate(
                    format!("{gp}stats"),
                    SynDataType::Float,
                    &[64, 2, r, bg],
                );
                if s16 {
                    let sm_params = u32_params(&[sl.t as u32, n as u32, 0u32, base, 1u32]);
                    gb.add_node(
                        "gaudium_attn_softmax16",
                        format!("{gp}softmax"),
                        &[sc, sl.cursor],
                        &[pg, stg],
                        &sm_params,
                    );
                } else {
                    let sm_params = u32_params(&[sl.t as u32, n as u32, 0u32, 0u32, 1u32, base]);
                    gb.add_node(
                        "gaudium_attn_softmax_chunk",
                        format!("{gp}softmax"),
                        &kv.inputs(&[sc, sl.cursor]),
                        &[pg, stg],
                        &sm_params,
                    );
                }
                let v_for_pv = if let Some(ref sv) = vsv {
                    let vtmp = gb.add_intermediate(
                        format!("{gp}v4dq"),
                        SynDataType::Bf16,
                        &[dh, KV_CHUNK, bg],
                    );
                    gb.add_node(
                        "gaudium_attn_v4dq",
                        format!("{gp}v4dq"),
                        &[vv[g], sv[g]],
                        &[vtmp],
                        &[],
                    );
                    vtmp
                } else {
                    vv[g]
                };
                let ag = gb.add_intermediate(
                    format!("{gp}ao_part"),
                    SynDataType::Float,
                    &[dh, r, bg],
                );
                gb.op_batch_gemm(format!("{gp}pv"), pg, v_for_pv, ag, false, false);
                aops.push(ag);
                sts.push(stg);
            }
            let ao_part =
                gb.add_intermediate(format!("{spfx}ao_part"), SynDataType::Float, &[dh, r, b]);
            let stats = gb.add_intermediate(
                format!("{spfx}stats"),
                SynDataType::Float,
                &[64, 2, r, b],
            );
            gb.op_concat(format!("{spfx}ao_cat"), &aops, ao_part, 2);
            gb.op_concat(format!("{spfx}st_cat"), &sts, stats, 3);
            let ao = gb.add_intermediate(format!("{spfx}ao"), SynDataType::Float, &[dh, r, nkv]);
            let comb_params = u32_params(&[nch as u32, 1u32]);
            gb.add_node(
                g_acomb,
                format!("{spfx}combine"),
                &[ao_part, stats],
                &[ao],
                &comb_params,
            );
            ao_s.push(ao);
        }
        for (sl, &ao) in slots.iter().zip(&ao_s) {
            let spfx = &sl.spfx;
            if can_fuse_attn_post_fp8(gb, spec, slots.len(), spfx, wpfx) {
                let cs = gb.get_or_add_persistent_tensor(
                    format!("{wpfx}core_cs"),
                    SynDataType::Float,
                    &[1],
                );
                let core_xq = gb.add_intermediate(
                    format!("{spfx}core_xq"),
                    SynDataType::Fp8_143,
                    &[nh * dh, sl.t],
                );
                gb.add_node(
                    "gaudium_attn_post_f32_fp8",
                    format!("{spfx}attn_post"),
                    &[ao, sl.qg, cs],
                    &[core_xq],
                    &[],
                );
                cores.push(core_xq);
            } else {
                let core = if gb.fp8_weights() {
                    gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, sl.t])
                } else {
                    gb.add_persistent_tensor(
                        format!("{spfx}core"),
                        SynDataType::Bf16,
                        &[nh * dh, sl.t],
                    )
                };
                gb.add_node(g_apost, format!("{spfx}attn_post"), &[ao, sl.qg], &[core], &[]);
                cores.push(core);
            }
        }
    }
    cores
}

/// Appends one Gated DeltaNet (`linear_attention`) layer (`Qwen3.5/3.8`).
#[allow(clippy::too_many_arguments)]
fn append_linear_layer(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    slot: TensorId,
    lpfx: &str,
    t: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    gb.set_fp8_weights(spec.fp8_weights); // [fp8 hook]
    let (qkvz, ba) = append_linear_proj(gb, spec, x, h_pre, lpfx, t);
    let core = append_gdn_core(gb, spec, qkvz, ba, slot, lpfx, lpfx, t);
    let attn = add_linear_bf16_interm(
        gb,
        core,
        &format!("{lpfx}W_o"),
        hv * dl,
        hid,
        t,
        &format!("{lpfx}attn"),
    );

    append_post_and_mlp(gb, spec, x, attn, lpfx, t, fused_anorm, wnext_norm)
}

/// The input norm (unless fused into the previous layer: `h_pre`) and the input projections of a
/// Gated DeltaNet layer over `t` rows: `(qkvz {qkvz_dim, t}, ba {ba_dim, t})`.
pub(crate) fn append_linear_proj(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    lpfx: &str,
    t: u64,
) -> (TensorId, TensorId) {
    let hid = spec.hidden;
    let qkvz_dim = spec.gdn_qkvz_dim();
    let ba_dim = spec.gdn_ba_dim();
    let h = match h_pre {
        Some(h_in) => h_in,
        None => add_rmsnorm(gb, spec, x, &format!("{lpfx}w_in"), &format!("{lpfx}h"), t),
    };

    let qkvz = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_qkvz"),
        hid,
        qkvz_dim,
        t,
        &format!("{lpfx}qkvz"),
    );
    let ba = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_ba"),
        hid,
        ba_dim,
        t,
        &format!("{lpfx}ba"),
    );
    (qkvz, ba)
}

/// The plain DeltaNet state transition, before the output norm and gate. Keeping the
/// unnormalised rows lets a K=0 slot join the replay slots for their common projection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_gdn_recurrence(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    qkvz: TensorId,
    ba: TensorId,
    slot: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
) -> TensorId {
    if spec.chunk_slots > 0 {
        return direct_gdn::graph::layer(gb, spec, [qkvz, ba, slot], None, wpfx, spfx, t);
    }
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    let qkv = spec.gdn_qkv_dim();
    let hvp = spec.gdn_hvp();

    let conv_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_w"), SynDataType::Float, &[qkv, 4]);
    let conv_b =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_b"), SynDataType::Float, &[qkv]);
    let cs_in = gb.add_persistent_tensor(format!("{spfx}cs_in"), SynDataType::Float, &[qkv, 3, 1]);
    let cs_out = gb.add_persistent_tensor(format!("{spfx}cs_out"), SynDataType::Float, &[qkv, 3]);
    let cs_ckpt =
        gb.add_persistent_tensor(format!("{spfx}cs_ckpt"), SynDataType::Float, &[qkv, 3, 1]);

    let q = gb.add_persistent_tensor(format!("{spfx}q"), SynDataType::Float, &[dl, hv, t]);
    let k = gb.add_persistent_tensor(format!("{spfx}k"), SynDataType::Float, &[dl, hv, t]);
    let v = gb.add_persistent_tensor(format!("{spfx}v"), SynDataType::Float, &[dl, hv, t]);
    let zero_flag = u32_params(&[0u32]);
    gb.add_node(
        "gaudium_gdn_prep",
        format!("{spfx}gdn_prep"),
        &[qkvz, conv_w, cs_in, conv_b, slot],
        &[q, k, v, cs_out, cs_ckpt],
        &zero_flag,
    );

    let a_log = gb.get_or_add_persistent_tensor(format!("{wpfx}A_log"), SynDataType::Float, &[hvp]);
    let dt_bias =
        gb.get_or_add_persistent_tensor(format!("{wpfx}dt_bias"), SynDataType::Float, &[hvp]);
    let eg = gb.add_persistent_tensor(format!("{spfx}eg"), SynDataType::Float, &[hvp, t]);
    let beta = gb.add_persistent_tensor(format!("{spfx}beta"), SynDataType::Float, &[hvp, t]);
    gb.add_node(
        "gaudium_gdn_gate",
        format!("{spfx}gdn_gate"),
        &[ba, a_log, dt_bias],
        &[eg, beta],
        &[],
    );

    let s_in =
        gb.add_persistent_tensor(format!("{spfx}S_in"), SynDataType::Float, &[64, 256, hv, 1]);
    let s_out =
        gb.add_persistent_tensor(format!("{spfx}S_out"), SynDataType::Float, &[64, 256, hv]);
    let s_ckpt = gb.add_persistent_tensor(
        format!("{spfx}S_ckpt"),
        SynDataType::Float,
        &[64, 256, hv, 1],
    );
    let o = gb.add_persistent_tensor(format!("{spfx}o"), SynDataType::Float, &[dl, hv, t]);
    gb.add_node(
        "gaudium_gdn_f32",
        format!("{spfx}gdn"),
        &[s_in, q, k, v, eg, beta, slot],
        &[o, s_out, s_ckpt],
        &zero_flag,
    );
    o
}

/// The recurrence of a Gated DeltaNet layer over `t` rows: the causal conv (its state `cs_in` ->
/// `cs_out`), the gates, the gated delta rule (state `S_in` -> `S_out`, both read and written at
/// checkpoint slot `slot`) and the gated norm -> `core {hv * dl, t}`. `wpfx` names the layer's
/// weights; `spfx` the core's own tensors and nodes (the states among them): the layer's prefix
/// for one stream, one prefix per lane in a batched step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_gdn_core(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    qkvz: TensorId,
    ba: TensorId,
    slot: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
) -> TensorId {
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    if spec.chunk_slots > 0 && t == 1 {
        let cursor = gb.get_or_add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
        let core = gb.add_persistent_tensor(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t]);
        direct_gdn::graph::one(gb, spec, [qkvz, ba, slot, cursor], None, spec.chunk_slots, wpfx, spfx, None, core);
        return core;
    }
    let o = append_gdn_recurrence(gb, spec, qkvz, ba, slot, wpfx, spfx, t);
    let zero_flag = u32_params(&[0u32]);
    let norm_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}norm_w"), SynDataType::Float, &[dl]);
    if can_fuse_gdn_post_fp8(gb, spec, spfx, wpfx) {
        let cs = gb.get_or_add_persistent_tensor(
            format!("{wpfx}core_cs"),
            SynDataType::Float,
            &[1],
        );
        let core_xq =
            gb.add_intermediate(format!("{spfx}core_xq"), SynDataType::Fp8_143, &[hv * dl, t]);
        gb.add_node(
            "gaudium_gdn_post_fp8",
            format!("{spfx}gdn_post"),
            &[o, qkvz, norm_w, cs],
            &[core_xq],
            &zero_flag,
        );
        return core_xq;
    }
    let core = gb.add_persistent_tensor(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t]);
    gb.add_node(
        "gaudium_gdn_post",
        format!("{spfx}gdn_post"),
        &[o, qkvz, norm_w],
        &[core],
        &zero_flag,
    );
    core
}

/// Builds the embedding gather graph `g_qwen_embed_T{t}`: `ids {T}` -> `x0 {HID, T}`.
pub fn build_embed_graph(spec: &ModelSpec, t: u64) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_qwen_embed_T{t}"));
    let table =
        gb.add_persistent_tensor("embed_table", SynDataType::Bf16, &[spec.hidden, spec.vocab]);
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[t]);
    let x0 = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[spec.hidden, t]);
    gb.op_gather_bf16("embed", table, ids, x0, 1);
    gb
}

/// Builds the shared `T = 1` readout graph `g_qwen_head_T1`.
pub fn build_head_t1_graph(spec: &ModelSpec) -> GraphBuilder {
    build_head_t1_graph_as(spec, None)
}

/// The readout of a sampled request (`g_qwen_shead_T1`): the on-card sampler in place of the
/// argmax, at the sequence index in `samp_pos0`. `elf_hashes` = the sampler kernels.
pub fn build_sampled_head_t1_graph(
    spec: &ModelSpec,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_head_t1_graph_as(spec, Some(elf_hashes))
}

fn build_head_t1_graph_as(spec: &ModelSpec, sampled: Option<&[(String, String)]>) -> GraphBuilder {
    let mut gb = GraphBuilder::new(if sampled.is_some() {
        "g_qwen_shead_T1"
    } else {
        "g_qwen_head_T1"
    });
    for (k, h) in sampled.unwrap_or(&[]) {
        gb.record_kernel_elf_hash(k, h);
    }
    let x_in = gb.add_persistent_tensor("x_in", SynDataType::Bf16, &[spec.hidden, 1]);
    let h_final = add_rmsnorm(&mut gb, spec, x_in, "w_final", "h_final", 1);
    let logits = crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, 1, "logits", true);
    if sampled.is_some() {
        let pos0 =
            gb.add_persistent_tensor(crate::engine::sampler::SAMP_POS0, SynDataType::Int32, &[1]);
        let at = crate::engine::sampler::SamplerAt {
            base: pos0,
            off: 0,
            role: 0,
        };
        crate::engine::sampler::append_sampler(&mut gb, logits, spec.vocab, 1, &at, "tokens");
        return gb;
    }
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, 1]);
    gb.op_argmax_bf16("argmax", logits, tokens, 0);
    gb
}

/// Builds the generic single-layer full-attention prefill graph `g_qwen_attn_T{t}_C{nch}`.
pub fn build_prefill_attn_layer_graph(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_qwen_attn_T{t}_C{nch}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let x_in = gb.add_persistent_tensor("x_in", SynDataType::Bf16, &[spec.hidden, t]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let rope_c = gb.add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    let _ = append_attn_layer(
        &mut gb, spec, x_in, None, cursor, rope_c, rope_s, "L_", t, nch, false, None,
    );
    gb
}

/// Builds the generic single-layer Gated DeltaNet prefill graph `g_qwen_lin_T{t}`.
pub fn build_prefill_linear_layer_graph(
    spec: &ModelSpec,
    t: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_qwen_lin_T{t}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let x_in = gb.add_persistent_tensor("x_in", SynDataType::Bf16, &[spec.hidden, t]);
    // `[state slot 0, valid rows]`: the conv prep and the recurrence stop at the valid rows, so a
    // tile padded past the prompt's end leaves the states as its prompt rows do
    let slot = gb.get_or_add_persistent_tensor("pf_rows", SynDataType::Int32, &[2]);
    let _ = append_linear_layer(&mut gb, spec, x_in, None, slot, "L_", t, false, None);
    gb
}

/// Builds the monolithic `n_layers`-deep decode step graph `g_qwen_step_C{nch}` (`T = 1`)
/// supporting both pure full-attention (`Qwen3-8B`) and hybrid GDN + attention (`Qwen3.8-27B`).
pub fn build_decode_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_decode_step_graph_as(spec, lmax, nch, elf_hashes, false)
}

/// The decode step of a sampled request (`g_qwen_sstep_C{nch}`): the same trunk, the on-card
/// sampler in place of the argmax (the row samples the token at sequence index `cursor + 1`).
/// `elf_hashes` must include the sampler kernels.
pub fn build_sampled_decode_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_decode_step_graph_as(spec, lmax, nch, elf_hashes, true)
}

fn build_decode_step_graph_as(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    let mut gb = GraphBuilder::new(if sampled {
        format!("g_qwen_sstep_C{nch}")
    } else {
        format!("g_qwen_step_C{nch}")
    });
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }

    let table = gb.get_or_add_persistent_tensor(
        "embed_table",
        SynDataType::Bf16,
        &[spec.hidden, spec.vocab],
    );
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[1]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    let slot = if spec.n_linear_layers() > 0 {
        Some(gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]))
    } else {
        None
    };

    let mut x = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[spec.hidden, 1]);
    gb.op_gather_bf16("embed", table, ids, x, 1);

    let mut h_pre: Option<TensorId> = None;
    let n_layers = spec.n_layers as usize;
    for l in 0..n_layers {
        let lpfx = format!("L{l}_");
        let next_w_owned;
        let next_h_owned;
        let wnext = if l + 1 < n_layers {
            next_w_owned = format!("L{}_w_in", l + 1);
            next_h_owned = format!("L{}_h", l + 1);
            Some((next_w_owned.as_str(), next_h_owned.as_str()))
        } else {
            next_w_owned = "w_final".to_string();
            next_h_owned = "h_final".to_string();
            Some((next_w_owned.as_str(), next_h_owned.as_str()))
        };

        let (out_x, next_h) = if spec.is_full_attention_layer(l) {
            append_attn_layer(
                &mut gb, spec, x, h_pre, cursor, rope_c, rope_s, &lpfx, 1, nch, true, wnext,
            )
        } else {
            append_linear_layer(
                &mut gb,
                spec,
                x,
                h_pre,
                slot.expect("zero_slot allocated"),
                &lpfx,
                1,
                true,
                wnext,
            )
        };
        x = out_x;
        h_pre = next_h;
    }

    let h_final = h_pre.expect("fused final norm produced by last layer");
    let logits = crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, 1, "logits", true);
    if sampled {
        let at = crate::engine::sampler::SamplerAt {
            base: cursor,
            off: 1,
            role: 0,
        };
        crate::engine::sampler::append_sampler(&mut gb, logits, spec.vocab, 1, &at, "tokens");
        return gb;
    }
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, 1]);
    gb.op_argmax_bf16("argmax", logits, tokens, 0);
    gb
}

// ============================================================================
// Live Gaudi 2 Qwen3 / Qwen3.5 / Qwen3.8 Engine
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct GdnLayerState {
    s: [u64; 2],
    s_bytes: u64,
    cs: [u64; 2],
    cs_bytes: u64,
}

/// Live Intel Gaudi 2 execution engine for Qwen3 (`Qwen3-8B`) and Qwen3.5/3.8 (`Qwen3.8-27B`) BF16 models.
///
/// Field declaration order ensures all `CompiledRecipe`s and `PinnedBuf`s are dropped
/// **before** `dev: HpuDevice` (which drains all streams and releases `/dev/accel/accel0`).
pub struct Qwen3Engine {
    spec: ModelSpec,
    max_ctx: u64,
    max_chunks: u64,
    prefill_tile: u64,
    driver_version: String,
    cache: RecipeCache,
    elf_hashes: Vec<(String, String)>,
    /// The FP8 inputs this load used (the activation-scale table as parsed, the cached
    /// matrices as found): part of the identity the host-RAM tier stamps entries with.
    fp8_id: String,

    // Recipes (must drop before `dev`)
    head_t1: CompiledRecipe,
    step_recipes: HashMap<u64, CompiledRecipe>, // keyed by nch (`core::chunks::recipe_chunk_counts`)
    embed_recipes: HashMap<u64, CompiledRecipe>,
    attn_layer_recipes: HashMap<(u64, u64), CompiledRecipe>, // (T, nch)
    lin_layer_recipes: HashMap<u64, CompiledRecipe>,         // T
    /// [prefill] two-tile wavefront recipes of the full tile (empty: the wavefront is off)
    wave_recipes: HashMap<prefill::WaveKey, CompiledRecipe>,
    // [moe hook] routed-experts prefill recipes (owns recipes: must drop before `dev`)
    moe_rx: moe_rt::RoutedPrefill,
    /// [moe] The routed-expert slot cache (`--moe-cache-mb`): host store mapped for the device,
    /// service thread, streams (must drop before `dev`).
    moe_slots: Option<crate::engine::moe_slots::SlotRt>,

    // Reusable pinned host staging buffers (must drop before `dev`)
    stage_io: PinnedBuf, // small scalar + logits D2H/H2D
    /// What the rows of the trunk's position tables hold, and the memory they are rewritten
    /// through (must drop before `dev`).
    rope: rope::RopeTables,
    /// Host ring of the log-probability readout (allocated at load, sized for the widest launch).
    lp_ring: lp_rt::LpRing,

    // HBM address maps (all sub-allocated from sealed arenas owned by `dev`)
    weights_addr: BTreeMap<String, u64>,
    kv_addr: BTreeMap<String, (u64, u64)>, // L{l}_kcache / vcache -> (addr, bytes)
    gdn_state: BTreeMap<usize, GdnLayerState>, // linear layer idx -> ping-pong S & cs buffers
    /// [prefill] tile-recipe forms, scratch region and per-recipe scratch layouts
    pf: prefill::TileRt,
    pf_x0: u64,
    pf_x1: u64,
    pf_ids: u64,
    pf_cursor: u64,
    /// [prefill] the last tiles run padded up the ladder (`q3_tile_pads`).
    pf_pads: bool,
    head_scratch: BTreeMap<String, u64>,
    step_launches: HashMap<u64, [PreparedLaunch; 2]>, // nch -> [gdn_parity]
    /// [step] the same recipes bound for enqueue-ahead K=0 decode: parity `p` reads its token
    /// from `[step_ids, step_tokens][p]` and its cursor from `[step_cursor, step_cursor_b][p]`,
    /// and writes its token to the other token buffer. Populated only when `step_k0_pipeline` is on.
    step_fb_launches: HashMap<u64, [PreparedLaunch; 2]>,
    /// [taps] the enqueue-ahead launches of the second pair of four (populated when step taps are on):
    /// the same bindings, with the tapped tensors' third and fourth buffers
    step_fb_launches_b: HashMap<u64, [PreparedLaunch; 2]>,
    step_k0_pipeline: bool,
    /// Tokens a sampled or MoE request produces before a step is enqueued behind another
    /// (`StepOpts::k0_hold`).
    step_k0_hold: u64,
    step_tap_names: Vec<String>,
    step_cursor_b: u64,
    /// Every address a single-row decode step binds but the caches and states (the weights, the
    /// step's buffers): a lane's one-row prompt binds its own caches and states beside them.
    step_base: BTreeMap<String, u64>,
    step_ids: u64,
    step_cursor: u64,
    step_tokens: u64,
    step_logits: u64,
    /// Bytes of the step recipes' `logits` buffer.
    step_logits_bytes: u64,
    hbm_bytes: [u64; 5],
    /// Per-request reset bookkeeping (mode, KV high-water mark, last reset time).
    reset: request_reset::ResetState,
    /// Prefix reuse: the table of kept positions, the device buffers of its slots, and what
    /// the running request does with them.
    prefix: prefix_cache::PrefixCache,
    prefix_slots: Vec<prefix_cache::SlotAddrs>,
    prefix_plan: prefix_cache::Plan,
    prefix_images: Vec<prefix_cache::ImageId>,
    /// Prefix reuse from host memory (`engine/host_tier.rs`) and the pinned ring its copies go
    /// through (host memory mapped for the device: must drop before `dev`).
    host: Option<host_tier::HostTier>,
    xfer: Option<crate::synapse::xfer::XferRing>,
    /// Prefix parking (`engine/park_tier.rs`, `--prefix-park-gb`): `None` unless it was asked
    /// for and the plan left room for it.
    park: Option<park_tier::ParkTier>,
    /// Print recipe / timing diagnostics (`Qwen3Config::verbose`).
    verbose: bool,
    live: Arc<LiveReporter>,
    // Speculative decoding runtime (owns recipes: must drop before `dev`)
    specdec: Option<spec::SpecRuntime>,
    /// Step taps (`--context-radar`, `--tap-capture`); its threads talk to NIC cores the device
    /// stops when it closes (must drop before `dev`).
    insight: Option<crate::engine::insight::Taps>,
    /// The circuit breaker of the request now running (`--circuit-breaker`), shared with the
    /// NIC watchdog's thread.
    breaker: Option<std::sync::Arc<crate::circuit_breaker::Breaker>>,
    // On-card sampler of the non-speculative path (owns recipes: must drop before `dev`);
    // `None`: the vocabulary or the kernel directory cannot carry it (host sampler instead).
    samp: Option<samp_rt::SampRt>,

    // Image input (recipes + pinned staging inside; must drop before `dev`)
    vision: Option<crate::vision::vit::VisionTower>,
    vision_req: vision_hooks::VisionRequestState,
    /// Prefill starts so far (a lane's prompt in slices restores what a start in between replaced).
    prefill_starts: u64,
    /// [fp8 hook] calibration load: running maxima of the GEMM input sites
    calib: Option<crate::engine::fp8_graph::ActCalibrator>,
    /// [kv8] K/V calibration load: running per-head maxima of the trunk's caches
    kv_calib: Option<crate::core::kv_cache::KvCalibration>,
    /// [kv8] What the FP8 scale tables were made from (`none` for BF16 caches): part of the
    /// identity the host-RAM tier stamps entries with.
    kv8_id: String,
    /// [step] device-trace windows (`--profile-steps`)
    prof: Option<prof_rt::ProfRt>,
    /// [lanes] the lanes of an engine loaded with `--parallel N > 1` (owns recipes: must drop
    /// before `dev`); `None`: one request at a time.
    lanes: Option<lanes_rt::LaneRt>,
    /// Count ledger of the running request's penalties (`sampler_penalty`).
    pen: crate::sampler_penalty::PenaltyState,
    /// The running request's grammar state (`crate::grammar`), when it has one.
    gram: Option<crate::grammar::constraint::Constraint>,
    /// The row the host pick of the current token sampled from (penalised, and masked to the
    /// grammar's tokens), kept for the log-probability readout of that token (`pick_penalised`;
    /// taken by `lp_rt::row_now`).
    lp_pen_row: Option<Vec<u16>>,

    // Device handle (dropped LAST!)
    dev: HpuDevice,
}

// SAFETY: `Qwen3Engine` exclusively owns its SynapseAI device context, streams, compiled recipes,
// pinned host buffers, and pre-validated launch descriptors. Moving ownership across threads (e.g.
// behind a `Mutex` in the HTTP server) is safe because no handle is accessed concurrently.
unsafe impl Send for Qwen3Engine {}

impl Drop for Qwen3Engine {
    fn drop(&mut self) {
        if self.dev.sync_all().is_err() || self.dev.is_undrained() {
            self.preserve_resources_for_teardown();
        }
    }
}

/// Minimum lane count before multi-lane vision engines allocate private decoder M-RoPE tables.
pub(super) const PER_LANE_ROPE_MIN_LANES: u64 = 2;

/// Whether a load with `n_lanes` and `has_rope` allocates private per-lane RoPE tables via the
/// verified `ln_use_per_lane_rope` gate. `rows_change`: requests rewrite rows (pictures, or two
/// forms of positions side by side).
pub(super) fn use_per_lane_rope(n_lanes: usize, rows_change: bool, has_rope: bool) -> bool {
    crate::verified::ln_use_per_lane_rope(
        n_lanes as u64,
        PER_LANE_ROPE_MIN_LANES,
        rows_change,
        has_rope,
    )
}

impl Qwen3Engine {
    /// Initializes the Gaudi 2 device, validates the model against the verified core, compiles/loads
    /// core recipes, plans & seals HBM arenas (`AllocGuard`), and uploads Safetensors weights.
    pub fn load(cfg: &Qwen3Config) -> Result<Self, String> {
        Self::load_or_plan(cfg, false)?
            .ok_or_else(|| "internal error: the load produced no engine".to_string())
    }

    /// Fills the recipe cache for `cfg` and prints its exact device memory plan WITHOUT opening
    /// the card (graph compilation needs only an initialized SynapseAI): every recipe a load
    /// compiles, plus the step and prefill recipes of every KV chunk count that a load only takes
    /// from the cache. Safe to run while another process owns the card.
    pub fn build_cache(cfg: &Qwen3Config) -> Result<(), String> {
        Self::load_or_plan(cfg, true).map(|_| ())
    }

    /// `plan_only`: stop after the recipes and the memory plan (`Ok(None)`), no device.
    fn load_or_plan(cfg: &Qwen3Config, plan_only: bool) -> Result<Option<Self>, String> {
        let t_start = Instant::now();
        let model_name = cfg
            .model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("gaudium-model")
            .to_string();

        let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
        spec.validate()
            .map_err(|e| format!("verified ModelSpec validation failed: {e}"))?;
        // mapped only (a GGUF model's tensors are decoded when the packer reads them)
        let store = open_weights(&cfg.model_dir, cfg.spec.as_ref(), cfg.verbose)?;
        // [moe/fp8 hook] run precision (and the FP8 calibration table) before any graph is built
        let fp8_act_table = crate::engine::fp8_pack::resolve_precision(cfg, &mut spec)?;
        // [kv8] the trunk's K/V dtype (and the FP8 calibration), before any graph is built
        let kv8_cal = kv8::resolve(cfg, &mut spec)?;

        let required_elfs: &[&str] = match spec.family {
            ModelFamily::Qwen3
                if spec.n_linear_layers() == 0
                    && !spec.is_moe()
                    && spec.head_dim == 128
                    && spec.n_kv_heads == 8
                    && spec.n_heads == 32 =>
            {
                QWEN3_G8Q4_ELFS
            }
            ModelFamily::Qwen35Dense
                if !spec.is_moe()
                    && spec.head_dim == 256
                    && spec.n_kv_heads == 4
                    && spec.n_heads == 24
                    && spec.gdn_k_heads == 16
                    && spec.gdn_v_heads == 48 =>
            {
                QWEN35_27B_ELFS
            }
            // [moe hook] Qwen3.5 MoE (DH=256 NKV=2 NH=16 HK=16 HV=32, dense-masked experts)
            ModelFamily::Qwen35Moe if crate::engine::moe::supported_shape(&spec) => {
                crate::engine::moe::QWEN35_MOE_ELFS
            }
            _ => {
                return Err(format!(
                    "Qwen3Engine currently supports dense Qwen3 (DH=128 NKV=8 NH=32) and dense Qwen3.5/3.8 hybrid (DH=256 NKV=4 NH=24 HK=16 HV=48); got family={:?}, DH={}, NKV={}, NH={}, HK={}, HV={}, moe={}",
                    spec.family,
                    spec.head_dim,
                    spec.n_kv_heads,
                    spec.n_heads,
                    spec.gdn_k_heads,
                    spec.gdn_v_heads,
                    spec.is_moe()
                ));
            }
        };

        let has_gdn = spec.n_linear_layers() > 0;
        let reset_mode = request_reset::ResetMode::from_config(cfg.request_reset.as_deref())?;
        // [lanes] several requests at once
        let n_lanes = served_lanes(cfg, &spec) as usize;
        // [lanes] the verify form of the speculative steps (several lanes: the replay form unless
        // a form was named)
        let step_opts = {
            let mut o = cfg.step.clone();
            o.gdn_verify = crate::engine::lane_verify(&cfg.step, n_lanes as u64);
            o
        };
        if (n_lanes as u64) < cfg.lanes {
            eprintln!(
                "[gaudium] lanes: {n_lanes} of the {} asked for (this engine, drafter or load has no batched steps for more)",
                cfg.lanes
            );
        }
        let max_ctx = align_up(cfg.max_ctx.max(KV_CHUNK), KV_CHUNK);
        let max_chunks = max_ctx / KV_CHUNK;
        let rope_plan = rope::RopePlan::new(&spec.rope_facts(), cfg.rope_scaling)?;
        rope_plan.check_ctx(max_ctx, KV_CHUNK)?;
        let pf_opts = prefill::PrefillOpts::from_config(cfg)?;
        // [moe] the routed-expert slot cache (`--moe-cache-mb`) or mixed-precision AutoRound plan,
        // before any graph is built
        let moe_cache = moe_cache_plan(cfg, &spec, n_lanes)?;
        let mut required_elfs: Vec<&'static str> = required_elfs.to_vec();
        moe_cache.apply(&mut spec, &mut required_elfs);
        let moe_plan = moe_cache.slots;
        if cfg.verbose || plan_only {
            if let Some(line) = moe_cache.describe(&spec) {
                eprintln!("[gaudium] {line}");
            }
        }
        for line in moe_cache.unused_asks(cfg) {
            eprintln!("[gaudium] {line}");
        }
        if let Some(ar) = moe_autoround_plan(cfg, &spec, n_lanes)? {
            for elf in ar.required_elfs() {
                if !required_elfs.contains(&elf) {
                    required_elfs.push(elf);
                }
            }
            if cfg.verbose || plan_only {
                eprintln!("[gaudium] {}", ar.describe(&spec));
            }
            spec.autoround_plan = Some(ar);
        }

        // 2. Configure TPC-C kernel ELFs & Synapse GC glue BEFORE opening SynapseAI
        let kenv = KernelEnv::configure_from_dir(&cfg.kernels_dir)?;
        let kv_dt = crate::engine::qwen3::kv8::trunk_dtype(&spec);
        if crate::verified::kv_is_fp8(kv_dt) {
            required_elfs.extend_from_slice(kv8::KV8_ELFS); // [kv8]
        } else if crate::verified::kv_is_k8v4(kv_dt) {
            required_elfs.extend_from_slice(kv8::K8V4_ELFS);
        }
        let elf_hashes = kenv.fingerprint_hashes(&required_elfs)?;
        // [prefill] the tile forms of this model; `prefill_tile` is the widest candidate until
        // the HBM plan below settles the width
        let mut pf = prefill::TileRt::new(pf_opts, &spec, max_ctx, &kenv, &elf_hashes)?;
        let prefill_tile = pf.tile();
        let super_tile = prefill_tile; // [moe hook] the tile the super-tile buffers are sized for

        // 3. Load SynapseAI & open Gaudi 2 device
        let api =
            Arc::new(SynapseApi::load_default().map_err(|e| format!("load libSynapse.so: {e}"))?);
        let driver_version = api.driver_version().unwrap_or_else(|_| "unknown".into());
        let t_open = Instant::now();
        // Declared before every recipe: recipes are dropped before the session / the device.
        let _compile_session = if plan_only {
            Some(
                crate::synapse::device::CompileSession::open(Arc::clone(&api))
                    .map_err(|e| format!("initialize SynapseAI (no device): {e}"))?,
            )
        } else {
            None
        };
        let dev_opt = if plan_only {
            None
        } else {
            Some(
                HpuDevice::open_gaudi2_with_teardown(Arc::clone(&api), cfg.teardown_err.clone())
                    .map_err(|e| format!("open Gaudi 2 device: {e}"))?,
            )
        };
        let live = LiveReporter::for_device(dev_opt.as_ref(), &cfg.model_dir);
        let (free_hbm, total_hbm) = match &dev_opt {
            Some(dev) => dev
                .memory_info()
                .map_err(|e| format!("query HBM info: {e}"))?,
            None => (0, 0),
        };
        // step taps: what the NIC-core features and the capture ask of this load (a plan without
        // a device plans the buffers as if the cores answered)
        let tap_model = ins_rt::tap_model(&spec, kv8::trunk_dtype(&spec));
        let tap_want = crate::engine::insight::want(
            &tap_model,
            max_ctx,
            n_lanes as u64,
            dev_opt.as_ref().map_or(
                crate::engine::insight::Cores::all(),
                crate::engine::insight::Cores::of,
            ),
            cfg.probes_file.as_deref(),
            cfg.steer_file.as_ref(),
        )?;
        // [step] device traces: the profiler's own device buffer is planned with the rest
        let prof = match &dev_opt {
            Some(dev) if !cfg.step.profile.is_empty() => Some(
                crate::synapse::profiler::Profiler::new(dev.device_id(), cfg.step.profile.clone())
                    .map_err(|e| format!("profiler: {e}"))?,
            ),
            _ => None,
        };
        let prof_bytes = match &prof {
            Some(p) => align_up(
                p.required_bytes()
                    .map_err(|e| format!("profiler memory query: {e}"))?,
                256,
            ),
            None => 0,
        };
        let open_s = t_open.elapsed().as_secs_f64();

        let cache = if cfg.no_cache {
            RecipeCache::disabled()
        } else if let Some(dir) = &cfg.cache_dir {
            RecipeCache::at_dir(dir)
        } else {
            RecipeCache::from_env()
        }.for_offcard_build(plan_only);

        if cfg.verbose || plan_only {
            if plan_only {
                eprintln!("[gaudium] build-cache: SynapseAI initialized without a device; the card is not opened");
            }
            eprintln!(
                "[gaudium] device=Gaudi2 driver={} HBM={:.2}/{:.2} GiB family={:?} layers={} (attn={}, lin={}) max_ctx={} ({} chunks)",
                driver_version,
                free_hbm as f64 / (1024.0 * 1024.0 * 1024.0),
                total_hbm as f64 / (1024.0 * 1024.0 * 1024.0),
                spec.family,
                spec.n_layers,
                spec.n_full_attention_layers(),
                spec.n_linear_layers(),
                max_ctx,
                max_chunks
            );
        }

        // 4. Build graph specs to calculate EXACT HBM layout up front
        let head_gb = build_head_t1_graph(&spec);
        // Eager plain decode-step chunks: decided by the verified core (`step_chunk_eager`),
        // which guarantees chunk 1, `max_chunks` (exact HBM layout and max workspace), and all
        // chunks when `plan_only` is set; intermediate chunks load lazily on first use.
        let chunk_counts = crate::core::chunks::recipe_chunk_counts(max_chunks);
        let step_eager: Vec<u64> = chunk_counts
            .iter()
            .copied()
            .filter(|&nch| {
                crate::verified::step_chunk_eager(nch, max_chunks, plan_only, cfg.spec.is_none())
            })
            .collect();
        let step_gbs: Vec<(u64, GraphBuilder)> = step_eager
            .iter()
            .map(|&nch| (nch, build_decode_step_graph(&spec, max_ctx, nch, &elf_hashes)))
            .collect();

        let base_specs = Qwen3BaseSpecs::collect(
            &spec,
            &head_gb,
            &step_gbs.last().unwrap().1,
            moe_plan.as_ref(),
            moe_cache.pack.as_ref(),
            super_tile,
            tap_want.as_ref(),
        )?;
        // the readout matrices this load's recipes bind: the K=0 readout and steps here, the
        // verify steps, the drafter and the lanes below; checked before the memory plan
        let mut bound_head = crate::engine::lm_head::BoundHead::default();
        bound_head.note_graph(&head_gb);
        for (_, g) in &step_gbs {
            bound_head.note_graph(g);
        }
        let Qwen3BaseSpecs {
            weight_specs,
            kv_specs,
            step_act_specs,
            head_act_specs,
            tap_lens,
        } = base_specs;

        // 5. Compile core recipes BEFORE HBM allocation so we know exact workspace requirements
        let t_comp = Instant::now();
        let mut head_t1 = head_gb
            .compile(Arc::clone(&api), &cache, &driver_version)
            .map_err(|e| format!("compile head_T1: {e}"))?;
        let mut step_recipes: HashMap<u64, CompiledRecipe> = HashMap::with_capacity(step_gbs.len());
        let mut max_ws = head_t1.ws_size;
        // Cached step recipes are loaded on several threads; the rest compile here in order.
        let mut step_cached = crate::synapse::graph::load_cached_parallel(
            step_gbs.len(),
            crate::synapse::graph::recipe_load_threads(),
            &api,
            &cache,
            &driver_version,
            |i| step_gbs[i].1.clone(),
        );
        for (idx, (nch, gb)) in step_gbs.iter().enumerate() {
            let nch = *nch;
            let r = match std::mem::replace(&mut step_cached[idx], Ok(None)) {
                Ok(Some(r)) => r,
                _ => gb
                    .compile(Arc::clone(&api), &cache, &driver_version)
                    .map_err(|e| format!("compile decode step (chunks={nch}): {e}"))?,
            };
            if cfg.verbose && (!r.from_cache || nch == 1 || nch == max_chunks) {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB",
                    r.name,
                    r.from_cache,
                    r.ws_size as f64 / (1024.0 * 1024.0)
                );
            }
            // The off-card pass also fills deferred chunks. Their workspaces do not
            // enlarge the resident plan or the smaller-image validation limit.
            if crate::verified::step_chunk_eager(nch, max_chunks, false, cfg.spec.is_none()) {
                max_ws = max_ws.max(r.ws_size);
                step_recipes.insert(nch, r);
            }
        }

        let mut attn_layer_recipes: HashMap<(u64, u64), CompiledRecipe> = HashMap::new();
        let mut lin_layer_recipes: HashMap<u64, CompiledRecipe> = HashMap::new();
        let mut wave_recipes: HashMap<prefill::WaveKey, CompiledRecipe> = HashMap::new();
        let mut embed_recipes: HashMap<u64, CompiledRecipe> = HashMap::new();
        // [moe hook] routed form: the routed-experts prefill recipe of a full tile
        let mut moe_rx = moe_rt::RoutedPrefill::prepare(
            &spec,
            prefill_tile,
            &elf_hashes,
            &api,
            &cache,
            &driver_version,
            cfg.verbose,
        )?;
        max_ws = max_ws.max(moe_rx.max_ws());
        // Sampled recipe families (separate from the greedy ones above, which stay as they are).
        // Decided by the same verified `step_chunk_eager` rule.
        let samp_eager: Vec<u64> = chunk_counts
            .iter()
            .copied()
            .filter(|&nch| {
                crate::verified::step_chunk_eager(nch, max_chunks, false, cfg.spec.is_none())
            })
            .collect();
        let mut samp = samp_rt::SampRt::prepare(
            &spec,
            &kenv,
            &elf_hashes,
            max_ctx,
            &samp_eager,
            &api,
            &cache,
            &driver_version,
            cfg.verbose,
        )?;
        if let Some(s) = &samp {
            max_ws = max_ws.max(s.max_ws());
            if plan_only {
                // The resident load only needs the sizing recipes in memory. Compile the
                // remaining sampled steps for disk and release each handle here.
                for &nch in chunk_counts.iter().filter(|nch| !samp_eager.contains(nch)) {
                    s.step_graph(&spec, max_ctx, nch)
                        .compile(Arc::clone(&api), &cache, &driver_version)
                        .map_err(|e| format!("compile sampled decode step (chunks={nch}): {e}"))?;
                }
            }
        }
        let mut specdec = match &cfg.spec {
            Some(sc) => Some(spec::SpecRuntime::prepare(
                // [lanes] a lane verifies at the narrowest width asked, or at the widest when its
                // rings hold the widest rows (the verified ring rule: the replay form keeps the
                // rows' updates there, the checkpoint form a state per row)
                &if n_lanes > 1 {
                    let mut lw = sc.clone();
                    let narrow =
                        crate::core::lanes::lane_width(sc.draft_k.iter().copied()).unwrap_or(1);
                    let wide =
                        crate::core::lanes::lane_width_wide(sc.draft_k.iter().copied()).unwrap_or(narrow);
                    let replay = step_opts.gdn_verify == crate::engine::step_opts::GdnVerify::Replay;
                    let ring = crate::core::lanes::lane_ring_rows(narrow + 1, wide + 1, replay);
                    // the narrow width and the widest one the rings hold (the same one when they
                    // hold the narrow rows only)
                    lw.draft_k = vec![narrow, crate::core::lanes::lane_wide_held(narrow, wide, ring)];
                    lw.draft_k.dedup();
                    lw
                } else {
                    sc.clone()
                },
                &spec,
                &kenv,
                &elf_hashes,
                max_ctx,
                max_chunks,
                prefill_tile,
                &api,
                &cache,
                &driver_version,
                cfg.verbose || plan_only,
                samp.is_some(),
                plan_only,
                &step_opts,
                n_lanes as u64,
            )?),
            None => None,
        };
        if let Some(sd) = &specdec {
            bound_head.merge(sd.bound_head());
            max_ws = max_ws.max(sd.max_ws());
            if plan_only {
                for &nch in chunk_counts.iter().filter(|&&nch| sd.needs_draft_graph(nch)) {
                    sd.draft_graph(&spec, nch).unwrap()
                        .compile(Arc::clone(&api), &cache, &driver_version)
                        .map_err(|e| format!("compile drafter first block C={nch}: {e}"))?;
                }
            }
        }
        // step taps: the verify steps' tapped tensors get their further buffers too
        if let (Some(sd), Some(w)) = (specdec.as_mut(), &tap_want) {
            sd.add_tap_buffers(w)?;
        }
        // [lanes] the batched step recipes and their buffers
        // (lookup rows are one stream's: the token history is the request's, and the launch
        // rule that keeps its last element inside the history is the single stream's loop)
        if n_lanes > 1 && specdec.as_ref().is_some_and(|sd| sd.keeps_history()) {
            return Err(
                "--draft-lookup: the lanes' steps keep no token history; use it with one stream".into(),
            );
        }
        // Vision tower (opt-in): planned before batched lane recipes so multi-lane vision engines
        // know whether per-lane decoder M-RoPE (`s{j}_rope_c` / `s{j}_rope_s`) is needed.
        let mut vision = vision_hooks::plan_vision(&spec, cfg)?;
        if let Some(v) = vision.as_mut() {
            max_ws = max_ws.max(v.precompile(&api, &cache, &driver_version, cfg.verbose)?);
        }
        let rope_table_bytes = weight_specs.get("rope_c").copied().unwrap_or(0);
        let per_lane_rope =
            use_per_lane_rope(n_lanes, vision.is_some() || rope_plan.two_forms(max_ctx), rope_table_bytes > 0);

        if n_lanes > 1 && specdec.as_ref().is_some_and(|sd| sd.rows_limited()) {
            return Err(
                "--draft-full-rows: the lanes' batched steps have no row limit by context length; use it with one stream"
                    .into(),
            );
        }
        let lane_head = std::cell::Cell::new(crate::engine::lm_head::BoundHead::default());
        let mut lane_plan = if n_lanes > 1 {
            let (family, sampler, k0) = match specdec.as_ref() {
                Some(sd) => (
                    lanes_rt::LaneFamily::Spec(sd.lane_graph(per_lane_rope)),
                    samp.is_some() && sd.handles_sampled(),
                    Some((
                        lanes_rt::LaneFamily::k0(&elf_hashes, &kenv, samp.is_some(), per_lane_rope)?,
                        samp.is_some(),
                    )),
                ),
                None => (
                    lanes_rt::LaneFamily::k0(&elf_hashes, &kenv, samp.is_some(), per_lane_rope)?,
                    samp.is_some(),
                    None,
                ),
            };
            let p = lanes_rt::LanePlan::prepare(
                n_lanes,
                &spec,
                max_ctx,
                max_chunks,
                family,
                sampler,
                k0,
                &|name| {
                    let mut b = lane_head.get();
                    b.note(name);
                    lane_head.set(b);
                    weight_specs.contains_key(name)
                        || is_weight_or_table(name)
                        || specdec.as_ref().is_some_and(|sd| sd.is_weight(name))
                },
                &api,
                &cache,
                &driver_version,
                cfg.verbose || plan_only,
                plan_only,
                !cfg.step.profile.is_empty(),
            )?;
            max_ws = max_ws.max(p.max_ws);
            Some(p)
        } else {
            None
        };
        // step taps: the batched steps' tapped tensors get their further buffers too
        let lane_tap_lens = match (lane_plan.as_mut(), &tap_want) {
            (Some(lp), Some(w)) => lp.add_tap_buffers(w)?,
            _ => ins_rt::CoreRead::new(),
        };
        // one readout matrix per load: a recipe that binds another one than the K=0 readout
        // would not produce K=0's tokens (the verified `lm_head_set_ok`)
        bound_head.merge(lane_head.get());
        bound_head.check(&spec)?;
        let recipes_s = t_comp.elapsed().as_secs_f64();
        if cfg.verbose || plan_only {
            eprintln!(
                "[gaudium] core recipes ready in {:.2}s (max_ws={:.2} MiB)",
                t_comp.elapsed().as_secs_f64(),
                max_ws as f64 / (1024.0 * 1024.0)
            );
        }

        if let Some(v) = vision.as_mut() {
            if plan_only && !cfg.vision_cache_sizes.is_empty() {
                let t0 = Instant::now();
                let (hit, compiled, ws) =
                    v.compile_into_cache(&api, &cache, &driver_version, &cfg.vision_cache_sizes)?;
                eprintln!(
                    "[gaudium] vision tower recipes of {} further image sizes: {hit} from the cache, {compiled} compiled ({:.2}s); largest workspace {:.2} MiB",
                    cfg.vision_cache_sizes.len(),
                    t0.elapsed().as_secs_f64(),
                    ws as f64 / (1024.0 * 1024.0)
                );
                if ws > max_ws {
                    return Err(format!(
                        "a vision tower recipe of a smaller image needs a workspace of {ws} bytes, more than the {max_ws} bytes planned from the largest image"
                    ));
                }
            }
        }
        let (vis_weights_bytes, vis_act_bytes) = vision.as_ref().map_or((0, 0), |v| {
            (v.hbm_weights_bytes(), v.hbm_act_bytes())
        });

        // 6. Compute exact arena sizes & check HBM fit via verified `core::hbm`!
        // [lanes] every lane holds what lane 0 holds (its caches and state rings), and the
        // batched steps have buffers of their own
        // (with a drafter, a lane also owns its step buffers and the drafter's context caches;
        // lane 0's are the speculative runtime's own)
        let spec_lane_bufs: Vec<(String, u64)> = if n_lanes > 1 {
            specdec
                .as_ref()
                .map(|sd| sd.lane_buffers())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        // [prefill] the wavefront's second buffer set, when this load can run two tiles in flight
        pf.set_wave_taps(match (&specdec, cfg.fp8_calibrate || spec.is_moe()) {
            (_, true) => None,
            (Some(sd), false) => sd.wave_taps(),
            (None, false) => Some(0),
        });
        let fixed_plan = Qwen3FixedPlan::new(
            &spec,
            &weight_specs,
            &kv_specs,
            &head_act_specs,
            &step_act_specs,
            prefill_tile,
            n_lanes,
            specdec.as_ref().map_or(1, |sd| sd.gdn_slots()),
            specdec.as_ref().map_or(1, |sd| sd.gdn_state_slots()),
            &spec_lane_bufs,
            lane_plan.as_ref().map_or(0, |p| p.act_bytes()),
            rope_table_bytes,
            per_lane_rope,
            vis_weights_bytes,
            vis_act_bytes,
            q3_align256(pf.wave_buf_bytes(&spec, prefill_tile)),
            specdec.as_ref().map_or([0u64; 3], |sd| sd.planned_bytes()),
            specdec.as_ref().map_or(0, |sd| sd.shared_bytes()),
        );
        let headroom = crate::core::hbm::HBM_HEADROOM_BYTES;

        // [prefill] the widest tile whose recipe scratch fits beside the rest of this plan, and
        // that width's full-tile recipes (their workspaces are part of the plan)
        let (raw_pf_scratch_bytes, pf_ws) = {
            let other = fixed_plan.other_for_settle();
            let spec_shared = fixed_plan.spec_shared;
            let fits = |scratch: u64, ws: u64| {
                let ws = q3_align256(max_ws.max(ws).max(MIN_SHARED_WORKSPACE_BYTES));
                match &dev_opt {
                    Some(dev) => dev
                        .check_plan_fits(
                            other
                                .saturating_add(q3_align256(crate::verified::ds_shared_scratch(
                                    scratch,
                                    spec_shared,
                                )))
                                .saturating_add(ws),
                            headroom,
                        )
                        .is_ok(),
                    // plan only (the card is not opened): the widest tile; a load that finds it
                    // does not fit settles on a narrower one and compiles that width's recipes
                    None => true,
                }
            };
            pf.settle(
                &spec,
                max_ctx,
                max_chunks,
                &elf_hashes,
                &api,
                &cache,
                &driver_version,
                &mut attn_layer_recipes,
                &mut lin_layer_recipes,
                &mut embed_recipes,
                &mut wave_recipes,
                cfg.verbose,
                &fits,
            )?
        };
        let prefill_tile = pf.tile();
        max_ws = max_ws.max(pf_ws);

        // Last-tile recipes: a prompt whose length is not a multiple of the tile ends in a
        // narrower tile, which has its own embed / attention / DeltaNet recipes. With padding
        // (`q3_tile_pads`) its widths are the ladder's (also for the pieces of a tail at
        // the context's end), at every chunk count (`q3_tile_keys`); without it, every row count
        // 1 .. tile-1. Those of the first KV chunk (every prompt below one chunk, i.e. most chat
        // requests) are taken from the recipe cache here, on several threads, so a new prompt
        // length does not load or compile them inside a request. `build_cache` compiles every
        // tile key a prompt runs (padded), or the first and the last chunk count (unpadded).
        let pf_pads = q3_tile_pads(cfg.fp8_calibrate || cfg.kv_calibrate);
        let tile_keys = q3_tile_keys(max_ctx, prefill_tile, max_chunks, pf_pads);
        if prefill_tile > 1 {
            let t_tail = Instant::now();
            let tails = q3_tail_widths(&tile_keys, prefill_tile, pf_pads);
            let threads = crate::synapse::graph::recipe_load_threads();
            let n = tails.len();
            // jobs: [attn (T, 1)] ++ [embed T] ++ [lin T, hybrid models only]
            let kinds = if has_gdn { 3 } else { 2 };
            let describe = |pf: &prefill::TileRt, i: usize| -> GraphBuilder {
                let t = tails[i % n];
                match i / n {
                    0 => pf.attn_graph(&spec, t, max_ctx, 1, &elf_hashes),
                    1 => build_embed_graph(&spec, t),
                    _ => pf.lin_graph(&spec, t, &elf_hashes),
                }
            };
            let mut loaded = crate::synapse::graph::load_cached_parallel(
                kinds * n,
                threads,
                &api,
                &cache,
                &driver_version,
                |i| describe(&pf, i),
            );
            let (mut hits, mut built, mut tail_ws) = (0u64, 0u64, 0u64);
            for (i, slot) in loaded.iter_mut().enumerate() {
                let t = tails[i % n];
                let r = match std::mem::replace(slot, Ok(None)) {
                    Ok(Some(r)) => Some(r),
                    _ if plan_only => Some(
                        describe(&pf, i)
                            .compile(Arc::clone(&api), &cache, &driver_version)
                            .map_err(|e| format!("compile last-tile recipe T={t}: {e}"))?,
                    ),
                    _ => None,
                };
                let Some(r) = r else { continue };
                if r.from_cache {
                    hits += 1;
                } else {
                    built += 1;
                }
                tail_ws = tail_ws.max(r.ws_size);
                // a tile recipe's scratch tensors get their places in the planned region
                match i / n {
                    0 => {
                        let gb = describe(&pf, i);
                        pf.register_attn(&gb, t, 1)?;
                        attn_layer_recipes.insert((t, 1), r);
                    }
                    1 => {
                        embed_recipes.insert(t, r);
                    }
                    _ => {
                        let gb = describe(&pf, i);
                        pf.register_lin(&gb, t)?;
                        lin_layer_recipes.insert(t, r);
                    }
                }
            }
            // later chunk counts of the last tiles: compiled by `build_cache` only (every key a
            // padded prefill runs; the last chunk count of each width unpadded, to measure the
            // largest workspace one can need)
            let mut far_ws = 0u64;
            let mut far = 0u64;
            if plan_only {
                let later = q3_later_attn_keys(&tile_keys, prefill_tile, max_chunks, pf_pads, &tails);
                for (t, nch) in later {
                    let r = pf
                        .attn_graph(&spec, t, max_ctx, nch, &elf_hashes)
                        .compile(Arc::clone(&api), &cache, &driver_version)
                        .map_err(|e| format!("compile last-tile attn T={t} C={nch}: {e}"))?;
                    far_ws = far_ws.max(r.ws_size);
                    far += 1;
                }
            }
            max_ws = max_ws.max(tail_ws).max(far_ws);
            if cfg.verbose || plan_only {
                eprintln!(
                    "[gaudium] last-tile recipes ({} widths{}, first chunk): {hits} from the cache, {built} compiled, {} left for first use ({:.2}s); largest workspace {:.2} MiB{}",
                    n,
                    if pf_pads { ", padded up the ladder" } else { "" },
                    (kinds * n) as u64 - hits - built,
                    t_tail.elapsed().as_secs_f64(),
                    tail_ws as f64 / (1024.0 * 1024.0),
                    if far > 0 {
                        format!(
                            ", {far} at later chunk counts {:.2} MiB",
                            far_ws as f64 / (1024.0 * 1024.0)
                        )
                    } else {
                        String::new()
                    }
                );
            }
            if plan_only {
                // unpadded, the attention recipe of a last tile reads the chunks it ends in:
                // those between the first and the last chunk count are left to their first use
                let later = if pf_pads {
                    0
                } else {
                    tile_keys
                        .iter()
                        .filter(|&&(t, nch)| t < prefill_tile && nch > 1 && nch < max_chunks)
                        .count()
                };
                crate::engine::prefill_shapes::report(
                    "qwen3",
                    max_ctx,
                    tile_keys.len() - later,
                    &[(
                        later,
                        format!(
                            "attention recipes of last tiles of 1..{prefill_tile} rows at 2..{} chunks (a calibration load's last tiles run unpadded)",
                            max_chunks.saturating_sub(1),
                        ),
                    )],
                );
            }
        }
        // the drafter's context recipes of every tile a prompt runs (the MTP head's per width and
        // chunk count; a block drafter's at a tile narrower than the full one)
        if plan_only {
            if let Some(sd) = specdec.as_ref() {
                let image = cfg.vision_plan_patches() > 0;
                let mut all = tile_keys.clone();
                all.extend(
                    crate::core::chunks::recipe_chunk_counts(max_chunks).into_iter().map(|c| (prefill_tile, c)),
                );
                let mut n_ctx = 0u64;
                for &(t, nch) in &all {
                    for gb in sd.prefill_ctx_graphs(&spec, prefill_tile, t, nch, image) {
                        let name = gb.recipe_name().to_string();
                        gb.compile(Arc::clone(&api), &cache, &driver_version)
                            .map_err(|e| format!("compile {name}: {e}"))?;
                        n_ctx += 1;
                    }
                }
                if cfg.verbose && n_ctx > 0 {
                    eprintln!("[gaudium] drafter context recipes of the prefill tiles: {n_ctx}");
                }
            }
        }
        // [moe hook] the routed-experts recipe of every padded last-tile width
        if plan_only && pf_pads {
            let widths: std::collections::BTreeSet<u64> = tile_keys.iter().map(|k| k.0).collect();
            moe_rt::build_widths(
                &spec,
                prefill_tile,
                &widths,
                &api,
                &cache,
                &driver_version,
                cfg.verbose,
            )?;
        }
        let base_plan = fixed_plan.with_prefill_and_ws(raw_pf_scratch_bytes, max_ws, prof_bytes);
        let base_total = base_plan.base_total;
        let pfx_slot_bytes = base_plan.fixed.pfx_slot_bytes;
        let lane_bytes = base_plan.fixed.lane_bytes;
        let n_lin = base_plan.fixed.n_lin;
        let s_one_bytes = base_plan.fixed.s_one_bytes;
        let cs_one_bytes = base_plan.fixed.cs_one_bytes;
        let pfx_why_not = if !has_gdn {
            Some("this model has no recurrent layers to keep a state of")
        } else if cfg.fp8_calibrate {
            Some("a calibration load prefills every row")
        } else if reset_mode != request_reset::ResetMode::Auto {
            Some("the request reset mode zeroes the K/V rows of every request")
        } else if specdec.as_ref().is_some_and(|sd| !sd.prefix_reuse_ok()) {
            Some("not validated for this drafter")
        } else {
            None
        };
        let pfx_wanted = if pfx_why_not.is_none() {
            cfg.prefix_slots
        } else {
            0
        };
        // [lanes] N lanes of the requested context fit, or the load is refused with the numbers
        // (the context of every lane is planned before anything that gives way to it)
        if n_lanes > 1 && dev_opt.is_some() {
            use crate::core::hbm::usable_hbm_bytes;
            let usable = usable_hbm_bytes(total_hbm, total_hbm.saturating_sub(free_hbm), headroom);
            let shared = crate::verified::ln_plan_shared(base_total, n_lanes as u64, lane_bytes);
            if let Err(short) =
                crate::core::lanes::plan_check(n_lanes as u64, lane_bytes, shared, usable)
            {
                let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
                let shared_1 = crate::verified::ln_plan_shared(
                    base_total.saturating_sub(base_plan.fixed.lane_rope_bytes),
                    n_lanes as u64,
                    lane_bytes,
                );
                let rope_per_extra = crate::verified::ln_lane_rope_bytes(
                    true,
                    base_plan.fixed.rope_table_bytes,
                    2,
                );
                let fit = crate::core::lanes::lanes_fit_with_extra(
                    lane_bytes,
                    rope_per_extra,
                    shared_1,
                    usable,
                    PER_LANE_ROPE_MIN_LANES,
                    vision.is_some(),
                    base_plan.fixed.rope_table_bytes > 0,
                );
                return Err(format!(
                    "--parallel {n_lanes} at {max_ctx} tokens per lane does not fit: each lane needs {:.2} GiB (K/V caches and DeltaNet state), the shared part (weights, step buffers, workspace) {:.2} GiB, together {:.2} GiB of the {:.2} GiB the card has usable, {:.2} GiB short. At this context at least {fit} lane(s) fit (conservative estimate using {n_lanes}-lane shared buffers and workspace; --parallel 1 needs no batched lane buffers); or lower the context per lane (--max-ctx / --model-ctx)",
                    gib(lane_bytes),
                    gib(shared),
                    gib(shared.saturating_add(lane_bytes.saturating_mul(n_lanes as u64))),
                    gib(usable),
                    gib(short),
                ));
            }
        }
        // prefix reuse: the same count of kept positions in every lane
        let lanes_u = n_lanes as u64;
        let pfx_granted = match &dev_opt {
            Some(_) => {
                use crate::core::hbm::{grant_prefix_slots, usable_hbm_bytes};
                let usable =
                    usable_hbm_bytes(total_hbm, total_hbm.saturating_sub(free_hbm), headroom);
                let all = crate::verified::ln_lane_pfx_ask(pfx_wanted, lanes_u);
                let fit = grant_prefix_slots(all, pfx_slot_bytes, base_total, usable);
                let granted = crate::core::lanes::prefix_per_lane(
                    crate::verified::pc_grant_checked(fit, pfx_slot_bytes, base_total, usable),
                    lanes_u,
                );
                if granted < pfx_wanted {
                    let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
                    eprintln!(
                        "[gaudium] prefix reuse: {granted} of {pfx_wanted} kept positions{} fit beside the context ({:.2} GiB each; the rest of the plan takes {:.2} of the {:.2} GiB the card has usable){}",
                        if n_lanes > 1 { " per lane" } else { "" },
                        gib(pfx_slot_bytes),
                        gib(base_total),
                        gib(usable),
                        if granted == 0 {
                            ": every request prefills its whole prompt"
                        } else {
                            ""
                        }
                    );
                }
                granted
            }
            // plan only (the card is not opened): what a load asks for
            None => pfx_wanted,
        };
        if let Some(why) = pfx_why_not.filter(|_| cfg.prefix_slots > 0) {
            eprintln!("[gaudium] prefix reuse: off ({why})");
        }
        let pfx_bytes_for_park =
            crate::verified::ln_lane_pfx_bytes(pfx_granted, pfx_slot_bytes, lanes_u);
        // Prefix parking (`--prefix-park-gb`): planned after everything else, in an arena of its
        // own. It takes what the plan above leaves, up to the size asked for, down to nothing.
        let park_plan: Option<park_tier::ParkPlan> = match cfg.park {
            None => None,
            Some(_) if specdec.as_ref().is_some_and(|sd| !sd.copied_rows_ok()) => {
                eprintln!(
                    "[gaudium] prefix park: off (a copy of a prompt's rows leaves this drafter's context behind)"
                );
                None
            }
            Some(pc) => {
                let planned = park_tier::plan(
                    &pc,
                    &park_tier::ParkGeometry {
                        caches: kv_specs.len() as u64,
                        heads: spec.n_kv_heads,
                        row_bytes: crate::core::kv_cache::row_bytes(
                            1,
                            spec.head_dim,
                            kv8::trunk_dtype(&spec),
                        ),
                        uniform_rows: crate::core::kv_cache::has_uniform_row_layout(
                            kv8::trunk_dtype(&spec),
                        ),
                        tile: prefill_tile,
                        state_bytes: n_lin * (s_one_bytes + cs_one_bytes),
                        ring_bytes: match specdec.as_ref() {
                            Some(sd) if sd.context_rows() > 0 => {
                                sd.planned_maps()[1].values().sum()
                            }
                            _ => 0,
                        },
                    },
                    lanes_u,
                    pfx_granted,
                    base_total.saturating_add(pfx_bytes_for_park),
                    dev_opt.as_ref().map(|_| {
                        crate::core::hbm::usable_hbm_bytes(
                            total_hbm,
                            total_hbm.saturating_sub(free_hbm),
                            headroom,
                        )
                    }),
                );
                match planned {
                    Ok(p) => Some(p),
                    Err(why) => {
                        eprintln!("[gaudium] prefix park: off ({why})");
                        None
                    }
                }
            }
        };
        let park_bytes = park_plan.as_ref().map_or(0, |p| p.bytes());
        // A compile-only run has no measurement of available HBM. These optional copies
        // follow the full device plan, including prefix reuse and parking.
        let usable = dev_opt.as_ref().map_or(0, |_| {
            crate::core::hbm::usable_hbm_bytes(total_hbm, total_hbm.saturating_sub(free_hbm), headroom)
        });
        let hbm_plan = base_plan.finalize(
            &spec,
            &pf,
            prefill_tile,
            max_ctx,
            max_chunks,
            &elf_hashes,
            pfx_granted,
            park_bytes,
            usable,
        )?;
        let weights_bytes = hbm_plan.base.fixed.weights_bytes;
        let gdn_slots = hbm_plan.base.fixed.gdn_slots;
        let s_ring_bytes = hbm_plan.base.fixed.s_ring_bytes;
        let cs_ring_bytes = hbm_plan.base.fixed.cs_ring_bytes;
        let gdn_state_bytes = hbm_plan.base.fixed.gdn_state_bytes;
        let kv_all = hbm_plan.base.fixed.kv_all;
        let pf_x_bytes = hbm_plan.base.fixed.pf_x_bytes;
        let pf_ids_bytes = hbm_plan.base.fixed.pf_ids_bytes;
        let pf_cursor_bytes = hbm_plan.base.fixed.pf_cursor_bytes;
        let pf_wave_bytes = hbm_plan.base.fixed.pf_wave_bytes;
        let spec_bytes = hbm_plan.base.fixed.spec_bytes;
        let pf_scratch_bytes = hbm_plan.base.pf_scratch_bytes;
        let ws_bytes = hbm_plan.base.ws_bytes;
        let pfx_bytes = hbm_plan.pfx_bytes;
        let kv_arena_bytes = hbm_plan.kv_arena_bytes;
        let vshadow_stride = hbm_plan.vshadow_stride;
        let vshadow_bytes = hbm_plan.vshadow_bytes;
        let planned_total = hbm_plan.planned_total;
        let act_bytes = hbm_plan.act_bytes;
        // [live] the same plan, buffer by buffer under named parts (the live record's
        // `hbm_detail`, and the lines below the plan total)
        let mem_report = hbm_plan.build_mem_report(
            &spec,
            &weight_specs,
            &kv_specs,
            &head_act_specs,
            &step_act_specs,
            &spec_lane_bufs,
            &pf,
            prefill_tile,
            max_ctx,
            max_chunks,
            lane_plan.as_ref(),
            park_plan.as_ref(),
            vision.as_ref(),
            specdec.as_ref(),
            plan_only,
            &model_name,
            cfg.spec.as_ref().map(|sc| sc.method_name()),
        );
        let vshadow_layers = hbm_plan.vshadow_layers;
        // every planned byte is in the report exactly once, or the report is not used
        let mem_report_ok = mem_report.matches_plan(planned_total);
        // The whole plan, before the fit check, so a refused configuration shows where it went.
        if cfg.verbose || plan_only {
            let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
            eprintln!(
                "[gaudium] HBM plan: total {:.2} GiB = trunk weights {:.2} + trunk KV {:.2} ({}) + state rings {:.2} ({} slots) + prefix reuse {:.2} ({} kept positions{}) + trunk activations {:.2} + drafter weights {:.2} + drafter caches {:.2} + drafter/verify activations {:.2} + workspace {:.2}{}{}",
                gib(planned_total),
                gib(weights_bytes),
                gib(kv_all.saturating_sub(gdn_state_bytes * lanes_u)),
                crate::core::kv_cache::kv_dtype_name(kv8::trunk_dtype(&spec)),
                gib(gdn_state_bytes * lanes_u),
                gdn_slots,
                gib(pfx_bytes),
                pfx_granted,
                if n_lanes > 1 {
                    format!(" per lane; {n_lanes} lanes")
                } else {
                    String::new()
                },
                gib(act_bytes),
                gib(spec_bytes[0]),
                gib(spec_bytes[1]),
                gib(spec_bytes[2]),
                gib(ws_bytes),
                match park_plan.as_ref() {
                    Some(pp) => format!(
                        " + prefix park {:.2} ({} slots of {} rows)",
                        gib(park_bytes),
                        pp.slots,
                        pp.slot_rows()
                    ),
                    None => String::new(),
                },
                if plan_only {
                    format!(" (card not opened: free HBM unknown, headroom {:.2} GiB)", gib(headroom))
                } else {
                    format!(
                        "; card free {:.2} of {:.2} GiB, headroom {:.2}",
                        gib(free_hbm),
                        gib(total_hbm),
                        gib(headroom)
                    )
                }
            );
            if mem_report_ok {
                mem_report.log_plan();
            }
        }
        let Some(mut dev) = dev_opt else {
            if pf.opts.half_probe > 0 {
                halfprobe::compile_only(
                    &spec,
                    prefill_tile,
                    max_ctx,
                    &pf.form,
                    &elf_hashes,
                    pf.elf_tile(),
                    &api,
                    &driver_version,
                )?;
            }
            eprintln!(
                "[gaudium] build-cache done in {:.1}s: recipes for max_ctx={} are in the cache; no engine loaded",
                t_start.elapsed().as_secs_f64(),
                max_ctx
            );
            return Ok(None);
        };
        dev.check_plan_fits(planned_total, headroom)
            .map_err(|e| format!("HBM plan check failed: {e}"))?;

        if cfg.verbose {
            eprintln!(
                "[gaudium] HBM plan fits: weights={:.2} GiB, kv+state={:.2} GiB, acts={:.2} MiB, ws={:.2} MiB",
                weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                kv_arena_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                act_bytes as f64 / (1024.0 * 1024.0),
                ws_bytes as f64 / (1024.0 * 1024.0),
            );
            if let Some(v) = vision.as_ref() {
                if v.is_host() {
                    eprintln!(
                        "[gaudium] HBM plan vision: host CPU (0.00 MiB HBM; max {} patches, {} image tokens)",
                        v.max_patches(),
                        v.max_tokens(),
                    );
                } else {
                    eprintln!(
                        "[gaudium] HBM plan vision (included above): weights={:.2} MiB, acts={:.2} MiB (max {} patches, {} image tokens)",
                        vis_weights_bytes as f64 / (1024.0 * 1024.0),
                        vis_act_bytes as f64 / (1024.0 * 1024.0),
                        v.max_patches(),
                        v.max_tokens(),
                    );
                }
            }
        }

        // 7. Allocate arenas and seal AllocGuard
        let mut weights_arena = dev
            .alloc_arena(weights_bytes, HbmCat::CatWeights, "weights_arena")
            .map_err(|e| format!("alloc weights arena: {e}"))?;
        let mut kv_arena = dev
            .alloc_arena(kv_arena_bytes, HbmCat::CatKv, "kv_state_arena")
            .map_err(|e| format!("alloc kv/state arena: {e}"))?;
        let mut act_arena = dev
            .alloc_arena(act_bytes, HbmCat::CatScratch, "act_arena")
            .map_err(|e| format!("alloc act arena: {e}"))?;
        // (nothing reads a parking slot before a copy has written it whole: not zero-filled)
        let park_base = match park_plan.as_ref() {
            Some(_) => Some(
                dev.alloc_arena(park_bytes, HbmCat::CatCheckpoints, "prefix_park_arena")
                    .map_err(|e| format!("alloc prefix park arena: {e}"))?
                    .base(),
            ),
            None => None,
        };

        let act_unit = crate::verified::ln_arena_unit();
        let suballoc = |arena: &mut HbmArena, bytes: u64| -> Result<u64, String> {
            let (addr, _off) = arena
                .suballoc(bytes.max(act_unit), act_unit)
                .map_err(|e| format!("arena suballoc: {e}"))?;
            Ok(addr)
        };

        let mut weights_addr = BTreeMap::new();
        for (name, &bytes) in &weight_specs {
            weights_addr.insert(name.clone(), suballoc(&mut weights_arena, bytes)?);
        }
        let mut kv_addr = BTreeMap::new();
        for (name, &bytes) in &kv_specs {
            kv_addr.insert(name.clone(), (suballoc(&mut kv_arena, bytes)?, bytes));
        }
        let mut gdn_state = BTreeMap::new();
        for l in 0..(spec.n_layers as usize) {
            if !spec.is_full_attention_layer(l) {
                let s0 = suballoc(&mut kv_arena, s_ring_bytes)?;
                let s1 = suballoc(&mut kv_arena, s_ring_bytes)?;
                let cs0 = suballoc(&mut kv_arena, cs_ring_bytes)?;
                let cs1 = suballoc(&mut kv_arena, cs_ring_bytes)?;
                gdn_state.insert(
                    l,
                    GdnLayerState {
                        s: [s0, s1],
                        s_bytes: s_one_bytes,
                        cs: [cs0, cs1],
                        cs_bytes: cs_one_bytes,
                    },
                );
            }
        }

        // prefix reuse: per kept position, the state buffers of every recurrent layer
        let mut prefix_slots: Vec<prefix_cache::SlotAddrs> = Vec::new();
        for _ in 0..pfx_granted {
            let mut m = prefix_cache::SlotAddrs::new();
            for l in 0..(spec.n_layers as usize) {
                if !spec.is_full_attention_layer(l) {
                    let s = suballoc(&mut kv_arena, s_one_bytes)?;
                    let cs = suballoc(&mut kv_arena, cs_one_bytes)?;
                    m.insert(l, (s, cs));
                }
            }
            prefix_slots.push(m);
        }

        // [lanes] lanes 1..N: the same buffers as lane 0's, each with its own prefix table
        let mut other_lanes = if n_lanes > 1 {
            let ctx_rows = specdec.as_ref().map_or(0, |sd| sd.context_rows());
            let mut sa = |bytes: u64| suballoc(&mut kv_arena, bytes);
            lanes_rt::allocate_lanes(
                n_lanes,
                &spec,
                &kv_specs,
                s_ring_bytes,
                s_one_bytes,
                cs_ring_bytes,
                cs_one_bytes,
                pfx_granted,
                &spec_lane_bufs,
                &|| {
                    prefix_cache::PrefixCache::new(
                        prefill_tile,
                        pfx_granted,
                        pfx_slot_bytes,
                        pfx_why_not.is_none(),
                        ctx_rows,
                    )
                },
                &|| request_reset::ResetState::new(reset_mode, cfg.verbose),
                &mut sa,
            )?
        } else {
            Vec::new()
        };

        let pf_x0 = suballoc(&mut act_arena, pf_x_bytes)?;
        let pf_x1 = suballoc(&mut act_arena, pf_x_bytes)?;
        let pf_ids = suballoc(&mut act_arena, pf_ids_bytes)?;
        let pf_cursor = suballoc(&mut act_arena, pf_cursor_bytes)?;

        // [prefill] one scratch region for every tile recipe
        let pf_scratch_base = suballoc(&mut act_arena, pf_scratch_bytes)?;
        pf.set_scratch_base(pf_scratch_base);
        if vshadow_bytes > 0 {
            for l in vshadow_layers {
                pf.vshadows.insert(l, suballoc(&mut act_arena, vshadow_stride)?);
            }
        }
        if cfg.verbose && vshadow_stride > 0 {
            eprintln!("[gaudium] retained prefill V: {vshadow_bytes} bytes allocated");
        }
        if pf_wave_bytes > 0 {
            let base = suballoc(&mut act_arena, pf_wave_bytes)?;
            pf.set_wave_addresses(&spec, prefill_tile, base, [pf_x0, pf_x1], pf_ids, pf_cursor);
        }
        let mut head_scratch = BTreeMap::new();
        for (name, &bytes) in &head_act_specs {
            head_scratch.insert(name.clone(), suballoc(&mut act_arena, bytes)?);
        }
        let mut step_act_addr = BTreeMap::new();
        for (name, &bytes) in &step_act_specs {
            step_act_addr.insert(name.clone(), suballoc(&mut act_arena, bytes)?);
        }
        moe_rx.set_super(&step_act_addr, super_tile); // [moe hook] super-tile prefill buffers
        // step taps: each buffer a core reads is placed in its room, in one window
        ins_rt::place(&tap_lens, &mut step_act_addr)?;
        // [lanes] the batched step's buffers and its inputs / outputs
        let lane_alloc = match lane_plan.as_ref() {
            Some(lp) => {
                let mut act = BTreeMap::new();
                // (each buffer as the plan counts it: `ln_lane_buf_bytes`)
                for (name, &bytes) in &lp.act_specs {
                    let b = crate::verified::ln_lane_buf_bytes(bytes);
                    act.insert(name.clone(), suballoc(&mut act_arena, b)?);
                }
                // step taps: each buffer a core reads is placed in its room, in one window
                ins_rt::place(&lane_tap_lens, &mut act).map_err(|e| format!("lanes: {e}"))?;
                let mut io = BTreeMap::new();
                let io_b = crate::verified::ln_lane_buf_bytes(lanes_rt::IO_SCALAR);
                for name in lanes_rt::io_names(lp.n) {
                    io.insert(name, suballoc(&mut act_arena, io_b)?);
                }
                if per_lane_rope {
                    let rope_b = crate::verified::ln_lane_buf_bytes(rope_table_bytes);
                    for b in &mut other_lanes {
                        b.rope_c = suballoc(&mut act_arena, rope_b)?;
                        b.rope_s = suballoc(&mut act_arena, rope_b)?;
                    }
                }
                Some((act, io))
            }
            None => None,
        };
        if let Some(v) = vision.as_mut() {
            v.allocate(&mut weights_arena, &mut act_arena)?;
        }

        if let Some(sd) = &mut specdec {
            sd.allocate(&mut dev, (pf_scratch_base, pf_scratch_bytes))?;
            if cfg.verbose {
                eprintln!(
                    "[gaudium] spec HBM plan: weights={:.2} GiB, drafter kv={:.2} MiB, acts={:.2} MiB, state rings={} slots ({:.2} GiB)",
                    spec_bytes[0] as f64 / (1024.0 * 1024.0 * 1024.0),
                    spec_bytes[1] as f64 / (1024.0 * 1024.0),
                    spec_bytes[2] as f64 / (1024.0 * 1024.0),
                    gdn_slots,
                    gdn_state_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
        }

        if prof_bytes > 0 {
            let addr = dev
                .dmalloc(prof_bytes, HbmCat::CatScratch, "profiler_trace_buffer")
                .map_err(|e| format!("alloc profiler buffer: {e}"))?;
            prof.as_ref()
                .expect("profiler planned")
                .set_user_buffer(addr)
                .map_err(|e| format!("profiler buffer: {e}"))?;
        }
        dev.seal_with_shared_workspace(ws_bytes)
            .map_err(|e| format!("seal HBM allocations: {e}"))?;

        // Every K/V cache and state ring starts as zeros (a masked row must be finite): filled
        // on the device while the weights upload, ahead of any launch on the compute stream.
        let t_zero = Instant::now();
        let mut zero_regions = vec![(kv_arena.base(), kv_arena_bytes)];
        if let Some(sd) = &specdec {
            zero_regions.extend(sd.cache_regions());
        }
        let zeroed_bytes = request_reset::enqueue_load_zero(&dev, &zero_regions)?;
        let zero_enqueue_s = t_zero.elapsed().as_secs_f64();

        let kv_only_bytes = kv_all.saturating_sub(gdn_state_bytes * n_lanes as u64);
        let hbm_bytes = [
            weights_bytes + spec_bytes[0],
            kv_only_bytes + spec_bytes[1],
            gdn_state_bytes * n_lanes as u64 + pfx_bytes + park_bytes,
            act_bytes + spec_bytes[2],
            ws_bytes,
        ];
        if mem_report_ok {
            // the live record groups the plan by what a part is for: `scratch` is the prefill
            // arena only, and the vision tower, the drafter's buffers, the step activations,
            // the prefill tile buffers and the workspace are named parts of `other`
            mem_report.publish_live(&live);
        } else {
            live.set_hbm_bytes(
                hbm_bytes[0],
                hbm_bytes[1],
                hbm_bytes[2],
                hbm_bytes[3],
                hbm_bytes[4],
            );
        }
        live.set_phase("loading", "uploading weights to HBM");

        head_t1
            .bind_shared_workspace(&dev)
            .map_err(|e| format!("bind head_T1 ws: {e}"))?;
        for r in step_recipes.values_mut() {
            r.bind_shared_workspace(&dev)
                .map_err(|e| format!("bind step ws: {e}"))?;
        }
        for r in attn_layer_recipes.values_mut() {
            r.bind_shared_workspace(&dev)
                .map_err(|e| format!("bind attn layer ws: {e}"))?;
        }
        for r in lin_layer_recipes.values_mut() {
            r.bind_shared_workspace(&dev)
                .map_err(|e| format!("bind lin layer ws: {e}"))?;
        }
        for r in embed_recipes.values_mut() {
            r.bind_shared_workspace(&dev)
                .map_err(|e| format!("bind embed ws: {e}"))?;
        }
        for r in wave_recipes.values_mut() {
            r.bind_shared_workspace(&dev)
                .map_err(|e| format!("bind wavefront ws: {e}"))?;
        }

        // 8. Upload weights + RoPE tables from zero-copy mmap Safetensors into `weights_arena`
        let before_upload_s = t_start.elapsed().as_secs_f64();
        let t_up = Instant::now();
        // what the host tier's identity says about this load's FP8 inputs: the table as parsed
        // (now), the cache files as used (after the upload)
        let fp8_table_id = crate::engine::fp8_pack::act_table_id(&fp8_act_table);
        // [moe/fp8 hook] FP8 checkpoints / FP8 device weights / MoE wide MLPs
        let ext_packer = crate::engine::fp8_pack::ExtPacker::new(
            &store,
            &spec,
            fp8_act_table,
            crate::engine::fp8_pack::cache_dir_of(cfg),
        );
        let mut packer = WeightPacker::new(&store, &spec);
        packer.ext = Some(&ext_packer);
        packer.kv8 = kv8_cal.as_ref(); // [kv8] the layers' scale tables
        packer.rope_gain = rope_plan.gain(max_ctx);

        // [moe] the slot cache: host store and books (its copies start after the upload)
        let mut moe_slots = match moe_plan {
            Some(p) => Some(crate::engine::moe_slots::SlotRt::new(
                &mut dev,
                &spec,
                p,
                prefill_tile,
                cfg.host_cache.as_deref(),
            )?),
            None => None,
        };
        let mut stage_upload = dev
            .alloc_pinned(STAGE_BUF_BYTES)
            .map_err(|e| format!("alloc pinned upload stage: {e}"))?;

        let t_rope = Instant::now();
        let (rope_c_bytes, rope_s_bytes) =
            crate::engine::packer::rope_tables(rope_plan.rope(rope::Positions::Native), max_ctx as usize);
        let rope_build_s = t_rope.elapsed().as_secs_f64();
        if let Some(&addr) = weights_addr.get("rope_c") {
            dev.upload_h2d_chunked(&rope_c_bytes, addr, &mut stage_upload)
                .map_err(|e| format!("upload rope_c: {e}"))?;
        }
        if let Some(&addr) = weights_addr.get("rope_s") {
            dev.upload_h2d_chunked(&rope_s_bytes, addr, &mut stage_upload)
                .map_err(|e| format!("upload rope_s: {e}"))?;
        }

        let mut uploaded_bytes = (rope_c_bytes.len() + rope_s_bytes.len()) as u64;
        if per_lane_rope {
            for b in &mut other_lanes {
                dev.upload_h2d_chunked(&rope_c_bytes, b.rope_c, &mut stage_upload)
                    .map_err(|e| format!("upload lane rope_c: {e}"))?;
                dev.upload_h2d_chunked(&rope_s_bytes, b.rope_s, &mut stage_upload)
                    .map_err(|e| format!("upload lane rope_s: {e}"))?;
                b.rope_rows = rope::RopeRows::loaded(max_ctx);
                uploaded_bytes += (rope_c_bytes.len() + rope_s_bytes.len()) as u64;
            }
        }
        // Trunk weights: packed on this thread, copied into a pinned ring by a few threads and
        // handed to the DMA without waiting for it (`synapse/upload.rs`).
        let mut pack_s = 0.0f64;
        // [dspine] a block drafter keys its host tables by samples of the BF16 `lm_head`: its
        // upload takes them from the staged bytes, and the load reads the matrix once
        let lm_heads_wanted = specdec.as_ref().and_then(|sd| sd.lm_heads_wanted(&spec));
        let mut lm_heads = None;
        let up_threads = crate::synapse::upload::H2dStreamer::default_threads();
        let mut up = crate::synapse::upload::H2dStreamer::new(
            &dev,
            crate::synapse::upload::RING_BUFS,
            crate::synapse::upload::RING_BUF_BYTES,
            up_threads,
        )
        .map_err(|e| format!("alloc pinned upload ring: {e}"))?;
        for (name, &addr) in &weights_addr {
            if name == "rope_c" || name == "rope_s" {
                continue;
            }
            let expected = weight_specs[name];
            // [moe] slot cache buffers: zeroed gate blocks and control, the initial tables,
            // the slots' share of each spilled layer's stacked experts (all of them go to the
            // host store); the staging tensors are written before every use
            if let Some(rt) = moe_slots.as_mut() {
                if name == MOE_GATE_REGION || name == crate::engine::moe::GATE_CTL {
                    dev.zero_hbm_chunked(addr, expected, &stage_upload)
                        .map_err(|e| format!("zero {name}: {e}"))?;
                    continue;
                }
                if name.starts_with(crate::engine::moe::STAGE_PFX) {
                    continue;
                }
                let layer = name
                    .strip_prefix('L')
                    .and_then(|r| r.split_once('_'))
                    .and_then(|(l, k)| Some((l.parse::<usize>().ok()?, k)));
                if let Some((l, key)) = layer.filter(|(l, _)| rt.layers().contains(l)) {
                    match key {
                        "ESLOT" => {
                            let t = rt
                                .initial_table(l)
                                .ok_or_else(|| format!("moe cache: no table of layer {l}"))?;
                            if t.len() as u64 != expected {
                                return Err(format!("moe cache: table '{name}' holds {} bytes != {expected}", t.len()));
                            }
                            up.put(&t, addr)
                                .map_err(|e| format!("upload weight '{name}': {e}"))?;
                            uploaded_bytes += expected;
                            continue;
                        }
                        "EW12" | "EW3" | "EQ12" | "EQ3" => {
                            let t_pack = Instant::now();
                            let full = match packer.concat_parts(name)? {
                                Some(parts) => std::borrow::Cow::Owned(parts.concat()),
                                None => packer.pack_weight(name)?,
                            };
                            pack_s += t_pack.elapsed().as_secs_f64();
                            let part = rt.take_stacked(l, key, &full)?;
                            if part.len() as u64 != expected {
                                return Err(format!(
                                    "moe cache: '{name}' slots hold {} bytes != expected graph tensor size {expected}",
                                    part.len()
                                ));
                            }
                            up.put(part, addr)
                                .map_err(|e| format!("upload weight '{name}': {e}"))?;
                            uploaded_bytes += expected;
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            // [moe] packed / AutoRound tier: the staging tensors are written before every use;
            // the identity table of the whole-layer expansion
            if moe_cache.pack.is_some() || spec.autoround_plan.is_some() {
                if name.starts_with(crate::engine::moe::STAGE_PFX) {
                    continue;
                }
                // hot slots start with no expert in them
                if name.ends_with("_HW12") || name.ends_with("_HW3") {
                    continue;
                }
                if name.ends_with("_HSTATE") {
                    up.put(&crate::engine::moe_pack::hot_state_init(), addr)
                        .map_err(|e| format!("upload weight '{name}': {e}"))?;
                    uploaded_bytes += expected;
                    continue;
                }
                if name == crate::engine::moe_pack::SRC_ALL {
                    let ids: Vec<u8> = (0..spec.n_experts as i32).flat_map(|e| e.to_le_bytes()).collect();
                    up.put(&ids, addr)
                        .map_err(|e| format!("upload weight '{name}': {e}"))?;
                    uploaded_bytes += expected;
                    continue;
                }
            }
            let t_pack = Instant::now();
            // a concatenation of checkpoint tensors goes up part by part, with no host copy
            if let Some(parts) = packer.concat_parts(name)? {
                pack_s += t_pack.elapsed().as_secs_f64();
                let total: u64 = parts.iter().map(|p| p.len() as u64).sum();
                if total != expected {
                    return Err(format!(
                        "weight '{name}' parts hold {total} bytes != expected graph tensor size {expected}"
                    ));
                }
                let mut at = addr;
                for part in parts {
                    up.put(part, at)
                        .map_err(|e| format!("upload weight '{name}': {e}"))?;
                    at += part.len() as u64;
                }
                uploaded_bytes += expected;
                continue;
            }
            let data = packer.pack_weight(name)?;
            pack_s += t_pack.elapsed().as_secs_f64();
            if data.len() as u64 != expected {
                return Err(format!(
                    "weight '{name}' packed size {} != expected graph tensor size {expected}",
                    data.len()
                ));
            }
            match lm_heads_wanted {
                // (bytes of the checkpoint's own mapping: the drafter gets the same slice)
                Some((lm, step, width))
                    if lm == name && matches!(data, std::borrow::Cow::Borrowed(_)) =>
                {
                    lm_heads = up
                        .put_sampled(&data, addr, step, width)
                        .map_err(|e| format!("upload weight '{name}': {e}"))?;
                }
                _ => up
                    .put(&data, addr)
                    .map_err(|e| format!("upload weight '{name}': {e}"))?,
            }
            uploaded_bytes += expected;
        }
        let up_stats = up
            .finish()
            .map_err(|e| format!("finish trunk weight upload: {e}"))?;
        let trunk_upload_s = t_up.elapsed().as_secs_f64();
        if cfg.verbose {
            let gib = up_stats.bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            eprintln!(
                "[gaudium] trunk weight upload: {:.2} GiB in {:.2}s ({:.2} GiB/s) = RoPE tables {:.2}s + packing {:.2}s + staging copy {:.2}s + direct file reads {:.2}s ({:.2} GiB not in the page cache) on {} threads + waiting for the link {:.2}s; {} transfers",
                gib,
                trunk_upload_s,
                gib / trunk_upload_s.max(1e-6),
                rope_build_s,
                pack_s,
                up_stats.copy_s,
                up_stats.direct_s,
                up_stats.direct_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                up_threads,
                up_stats.wait_s,
                up_stats.transfers
            );
        }
        if let Some(v) = vision.as_mut() {
            v.finish_load(&dev)?;
            uploaded_bytes += v.upload_weights(&dev, &store, &mut stage_upload)?;
        }
        // The sampler parameter tensors are bound like tables by every sampled recipe family
        // (they live in the activation arena; `samp_rsel` is the constant row selector 0).
        for (name, _) in crate::engine::sampler::sampler_param_specs() {
            weights_addr.insert(name.to_string(), step_act_addr[name]);
        }
        dev.upload_h2d_chunked(
            &[0u8; 4],
            weights_addr[crate::engine::sampler::SAMP_RSEL],
            &mut stage_upload,
        )
        .map_err(|e| format!("upload samp_rsel: {e}"))?;
        // [moe] the slot cache: each spilled layer's gate block in the region, then the thread
        if let Some(rt) = moe_slots.as_mut() {
            let region = weights_addr[MOE_GATE_REGION];
            let blk = crate::engine::moe::gate_block_elems(&spec) * 4;
            for (i, &l) in rt.layers().to_vec().iter().enumerate() {
                weights_addr.insert(format!("L{l}_EGATE"), region + i as u64 * blk);
            }
            rt.start(
                &spec,
                crate::engine::moe_slots::SlotAddrs {
                    weights: &weights_addr,
                    gate_region: region,
                },
            )?;
        }
        // [lanes] the batched steps bind the weights as the single-stream steps do
        let mut lane_rt = match (lane_plan, lane_alloc) {
            (Some(lp), Some((act, io))) => Some(lanes_rt::LaneRt::new(
                lp,
                other_lanes,
                act,
                &io,
                reset_mode,
            )),
            _ => None,
        };
        if let Some(rt) = lane_rt.as_mut() {
            rt.finish(&dev, &weights_addr)?;
        }
        let t_spec_fin = Instant::now();
        if let Some(sd) = &mut specdec {
            sd.finish(
                &dev,
                &spec,
                &packer,
                &mut stage_upload,
                cfg.cache_dir.as_deref().filter(|_| !cfg.no_cache),
                &weights_addr,
                &kv_addr,
                &gdn_state,
                pf_cursor,
                lm_heads.as_ref(),
            )?;
        }
        drop(lm_heads);
        let spec_finish_s = t_spec_fin.elapsed().as_secs_f64();
        // [lanes] every lane's share of the speculative runtime (context bounds start as loaded)
        let lane_bounds = match (lane_rt.as_mut(), specdec.as_ref()) {
            (Some(rt), Some(sd)) => rt.attach_spec(sd),
            _ => Vec::new(),
        };
        // [moe hook] routed form: bind the routed-experts prefill recipe, zero its padded rows
        moe_rx.finish(
            &dev,
            &spec,
            prefill_tile,
            [&pf.attn_pool(prefill_tile, 1), &pf.lin_pool(prefill_tile)],
            &stage_upload,
        )?;
        drop(stage_upload); // the upload staging memory is not needed after the load
        ext_packer.log_summary(cfg.verbose); // [moe/fp8 hook]
        let fp8_id = format!(
            "table={fp8_table_id}|cache_files={}",
            ext_packer.cache_files_id()
        );

        let logits_bytes = (spec.vocab as usize) * 2;
        // (a prefill tile's ids, its cursor and its `pf_rows` pair)
        let stage_io_bytes = logits_bytes
            .max(((prefill_tile as usize) * 4).next_multiple_of(64) + 64 + 8)
            .max(moe_rt::super_host_bytes(&spec, super_tile)? as usize)
            .max(4096);
        let stage_io = dev
            .alloc_pinned(stage_io_bytes)
            .map_err(|e| format!("alloc pinned io stage: {e}"))?;
        let rope = rope::RopeTables::new(&dev, rope_plan, max_ctx, vision.is_some())?;
        // the readout ring: every launch of this engine fits a slot (one row without a drafter)
        let lp_ring = lp_rt::LpRing::alloc(
            &dev,
            specdec.as_ref().map_or(0, |sd| sd.readout_rows()),
            spec.vocab * 2,
        )?;
        if cfg.verbose {
            eprintln!(
                "[gaudium] pinned host buffers: io stage {:.2} MiB, logprob ring {:.2} MiB (2 slots of {} rows)",
                stage_io_bytes as f64 / (1024.0 * 1024.0),
                lp_ring.bytes() as f64 / (1024.0 * 1024.0),
                lp_ring.cap_rows()
            );
        }

        if cfg.verbose {
            let dt = t_up.elapsed().as_secs_f64();
            eprintln!(
                "[gaudium] uploaded {:.2} GiB weights in {:.2}s ({:.2} GiB/s); total init {:.2}s",
                uploaded_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                dt,
                (uploaded_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / dt.max(1e-6),
                t_start.elapsed().as_secs_f64()
            );
        }

        // SAFETY: the compute stream belongs to `dev`.
        unsafe { dev.sync_stream(dev.compute_stream()) }
            .map_err(|e| format!("zero device state at load: {e}"))?;
        // (after the zero fill: a lane's context bound reads "none" until a request sets it)
        for &a in &lane_bounds {
            let none: Vec<u8> = [-1i32, -1].iter().flat_map(|v| v.to_le_bytes()).collect();
            dev.copy_h2d_sync(&none, a)
                .map_err(|e| format!("lane context bound H2D: {e}"))?;
        }
        if cfg.verbose {
            eprintln!(
                "[gaudium] KV caches + state rings zeroed on the device: {:.2} GiB (enqueue {:.1} ms; complete within {:.2}s of the seal, overlapped with the upload)",
                zeroed_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                zero_enqueue_s * 1000.0,
                t_zero.elapsed().as_secs_f64()
            );
        }

        // step taps: a tapped tensor is bound to the buffer of the launch's parity (`nc_tap_slot`)
        let tap_names: Vec<String> = tap_want.as_ref().map_or_else(Vec::new, |w| w.tensors.clone());
        // Pre-validate decode-step launches for BOTH GDN ping-pong parities (0 and 1)!
        let mut base_step_addrs = BTreeMap::new();
        for (k, &v) in &weights_addr {
            base_step_addrs.insert(k.clone(), v);
        }
        for (k, &(v, _)) in &kv_addr {
            base_step_addrs.insert(k.clone(), v);
        }
        for (k, &v) in &step_act_addr {
            base_step_addrs.insert(k.clone(), v);
        }

        let mut step_launches: HashMap<u64, [PreparedLaunch; 2]> =
            HashMap::with_capacity(step_recipes.len());
        // The binding pool of each parity is the same for every chunk count: built once.
        let parity_pool = |parity: usize| -> BTreeMap<String, u64> {
            let mut pool = base_step_addrs.clone();
            for (&l, st) in &gdn_state {
                pool.insert(format!("L{l}_S_in"), st.s[parity]);
                pool.insert(format!("L{l}_S_out"), st.s[1 - parity]);
                pool.insert(format!("L{l}_cs_in"), st.cs[parity]);
                pool.insert(format!("L{l}_cs_out"), st.cs[1 - parity]);
            }
            ins_rt::bind(&tap_names, &step_act_addr, parity, false, &mut pool);
            pool
        };
        let parity_pools = [parity_pool(0), parity_pool(1)];
        for (&nch, r) in &step_recipes {
            let build_for_parity = |parity: usize| -> Result<PreparedLaunch, String> {
                let exact = select_exact_bindings(r, &parity_pools[parity])?;
                r.prepare_launch(&exact)
                    .map_err(|e| format!("prepare decode step launch (parity={parity}): {e}"))
            };
            step_launches.insert(nch, [build_for_parity(0)?, build_for_parity(1)?]);
        }

        if let Some(s) = samp.as_mut() {
            s.finish(&dev, &base_step_addrs, &gdn_state, cfg.step.k0_pipeline, &tap_names)?;
        }

        let step_ids = *step_act_addr.get("ids").ok_or("missing step 'ids'")?;
        let step_cursor = *step_act_addr.get("cursor").ok_or("missing step 'cursor'")?;
        let step_tokens = *step_act_addr.get("tokens").ok_or("missing step 'tokens'")?;
        let step_logits = *step_act_addr.get("logits").ok_or("missing step 'logits'")?;
        let step_logits_bytes = step_act_specs["logits"];
        // [step] enqueue-ahead bindings of the same step recipes (`engine/qwen3_k0pipe.rs`)
        let step_cursor_b = step_act_addr["cursor_b"];
        let mut step_fb_launches: HashMap<u64, [PreparedLaunch; 2]> = HashMap::new();
        // [taps] the same launches bound to the tapped tensors' second pair of buffers
        let mut step_fb_launches_b: HashMap<u64, [PreparedLaunch; 2]> = HashMap::new();
        if cfg.step.k0_pipeline {
            for (&nch, r) in &step_recipes {
                let build_for = |parity: usize, second: bool| -> Result<PreparedLaunch, String> {
                    let mut pool = base_step_addrs.clone();
                    for (&l, st) in &gdn_state {
                        pool.insert(format!("L{l}_S_in"), st.s[parity]);
                        pool.insert(format!("L{l}_S_out"), st.s[1 - parity]);
                        pool.insert(format!("L{l}_cs_in"), st.cs[parity]);
                        pool.insert(format!("L{l}_cs_out"), st.cs[1 - parity]);
                    }
                    if parity == 1 {
                        pool.insert("ids".to_string(), step_tokens);
                        pool.insert("tokens".to_string(), step_ids);
                        pool.insert("cursor".to_string(), step_cursor_b);
                    }
                    ins_rt::bind(&tap_names, &step_act_addr, parity, second, &mut pool);
                    let exact = select_exact_bindings(r, &pool)?;
                    r.prepare_launch(&exact).map_err(|e| {
                        format!("prepare enqueue-ahead decode step launch (parity={parity}): {e}")
                    })
                };
                step_fb_launches.insert(nch, [build_for(0, false)?, build_for(1, false)?]);
                if !tap_names.is_empty() {
                    step_fb_launches_b.insert(nch, [build_for(0, true)?, build_for(1, true)?]);
                }
            }
        }

        live.set_phase("idle", "ready");
        if cfg.verbose {
            let total = t_start.elapsed().as_secs_f64();
            let upload_all = t_up.elapsed().as_secs_f64();
            eprintln!(
                "[gaudium] start-up {:.2}s = device open {:.2} + recipes {:.2} + plan/alloc/other {:.2} + trunk weights {:.2} + drafter/vision weights, tables and launches {:.2} + launch preparation {:.2}",
                total,
                open_s,
                recipes_s,
                (before_upload_s - open_s - recipes_s).max(0.0),
                trunk_upload_s,
                spec_finish_s,
                (upload_all - trunk_upload_s - spec_finish_s).max(0.0),
            );
        }

        let insight = match &tap_want {
            Some(w) => {
                // the radar reads each lane's key cache of its layer: lane 0's are the engine's
                // own, the others' are the lane sessions' (`rt.bufs`)
                let kcaches = match w.radar {
                    Some(r) => {
                        let name = (tap_model.kcache_name)(r.unit);
                        (0..r.lanes as usize)
                            .map(|lane| {
                                lanes_rt::lane_cache(&kv_addr, lane_rt.as_ref(), lane, &name)
                                    .ok_or_else(|| format!("no key cache {name} of lane {lane}"))
                            })
                            .collect::<Result<Vec<_>, String>>()?
                    }
                    None => Vec::new(),
                };
                let mut t = crate::engine::insight::Taps::build(w, &tap_model, &step_act_addr, kcaches, &dev, cfg.verbose)?;
                if let Some(sd) = specdec.as_ref() {
                    t.add_path(ins_rt::Path::Verify, sd.tap_addr(), &[String::new()]);
                }
                if let Some(rt) = lane_rt.as_ref() {
                    t.add_path(ins_rt::Path::Batched, rt.base(), &lanes_rt::tap_prefixes(rt.lanes()));
                }
                Some(t)
            }
            None => None,
        };
        let mut eng = Self {
            spec,
            max_ctx,
            max_chunks,
            prefill_tile,
            driver_version,
            cache,
            elf_hashes,
            fp8_id,
            head_t1,
            step_recipes,
            embed_recipes,
            attn_layer_recipes,
            lin_layer_recipes,
            wave_recipes,
            moe_rx,
            moe_slots,
            stage_io,
            rope,
            lp_ring,
            weights_addr,
            kv_addr,
            gdn_state,
            pf,
            pf_x0,
            pf_x1,
            pf_ids,
            pf_cursor,
            pf_pads,
            head_scratch,
            step_launches,
            step_fb_launches,
            step_fb_launches_b,
            step_k0_pipeline: cfg.step.k0_pipeline,
            step_k0_hold: cfg.step.k0_hold,
            step_tap_names: tap_names,
            step_cursor_b,
            step_base: base_step_addrs,
            step_ids,
            step_cursor,
            step_tokens,
            step_logits,
            step_logits_bytes,
            hbm_bytes,
            reset: request_reset::ResetState::new(reset_mode, cfg.verbose),
            prefix: prefix_cache::PrefixCache::new(
                prefill_tile,
                pfx_granted,
                pfx_slot_bytes,
                pfx_why_not.is_none(),
                specdec.as_ref().map_or(0, |sd| sd.context_rows()),
            ),
            prefix_slots,
            prefix_plan: prefix_cache::Plan::default(),
            prefix_images: Vec::new(),
            host: None,
            xfer: None,
            park: None,
            verbose: cfg.verbose,
            live,
            vision,
            vision_req: vision_hooks::VisionRequestState::default(),
            prefill_starts: 0,
            specdec,
            insight,
            breaker: None,
            samp,
            calib: cfg
                .fp8_calibrate
                .then(crate::engine::fp8_graph::ActCalibrator::new),
            kv_calib: cfg
                .kv_calibrate
                .then(crate::core::kv_cache::KvCalibration::default),
            kv8_id: kv8_cal
                .as_ref()
                .map_or_else(|| "none".to_string(), |t| t.id()),
            prof: prof.map(prof_rt::ProfRt::new),
            lanes: lane_rt,
            pen: crate::sampler_penalty::PenaltyState::default(),
            gram: None,
            lp_pen_row: None,
            dev,
        };
        eng.warm_prefill_tiles(cfg.prefill_warm_rows, cfg.verbose)?;
        // (the host tier keeps one share of its state per lane, swapped in with the lane)
        if crate::verified::ln_host_tier_ok(n_lanes as u64, true) {
            host_tier::attach(&mut eng, cfg)?;
        } else if cfg.host_cache.is_some() {
            eprintln!(
                "[gaudium] host-RAM tier of prefix reuse: off for an engine with {n_lanes} lanes (each lane keeps its prefixes on the card)"
            );
        }
        if let (Some(pp), Some(base), Some(pc)) = (park_plan, park_base, cfg.park) {
            eng.park = park_tier::attach(&mut eng, pp, base, &pc)?;
        }
        crate::hostmem::trim_allocator_heap();
        Ok(Some(eng))
    }

    /// Loads (or compiles into the recipe cache) the single-chunk prefill recipes of every
    /// prompt-tail length `1..=rows`. A prompt's last tile has `prompt_len mod prefill_tile` rows
    /// and one recipe set per length; without this the first request of a length loads them
    /// inside its time to first token (tens of milliseconds from the recipe cache, hundreds on a
    /// cache miss, measured on Gaudi 2 with the 64-layer hybrid model).
    fn warm_prefill_tiles(&mut self, rows: u64, verbose: bool) -> Result<(), String> {
        let rows = rows.min(self.prefill_tile.saturating_sub(1));
        if rows == 0 {
            return Ok(());
        }
        let t0 = Instant::now();
        let has_gdn = !self.gdn_state.is_empty();
        for t in 1..=rows {
            self.ensure_embed_recipe(t)?;
            self.ensure_attn_layer_recipe(t, 1)?;
            if has_gdn {
                self.ensure_lin_layer_recipe(t)?;
            }
            moe_rt::ensure(self, t)?; // [moe hook] routed-experts recipe of the tail's padded rows
        }
        if verbose {
            eprintln!(
                "[gaudium] prefill recipes of prompt-tail lengths 1..={rows} ready in {:.2}s",
                t0.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    pub fn max_ctx(&self) -> u64 {
        self.max_ctx
    }

    /// Reader of this engine's measured live `profile` block.
    pub fn live_profile(&self) -> crate::live_report::ProfileHandle {
        self.live.profile_handle()
    }

    pub(super) fn synapse_device_id(&self) -> u32 {
        self.dev.device_id()
    }

    /// Exact 5-category HBM ledger bytes `[weights, kv, state, scratch, workspace]`.
    pub fn hbm_bytes(&self) -> [u64; 5] {
        self.hbm_bytes
    }

    /// Whether a fatal stream-drain failure or abandoned staging buffer poisoned this engine.
    pub fn is_poisoned(&self) -> bool {
        self.dev.is_undrained() || self.stage_io.is_empty()
    }

    /// Optional shared teardown status populated if [`Drop`] cannot confirm clean device release.
    pub fn teardown_status(&self) -> Option<Arc<std::sync::Mutex<Option<String>>>> {
        Some(self.dev.teardown_status_handle())
    }

    /// [fp8 hook] The activation-scale table of a calibration load (`Qwen3Config::fp8_calibrate`).
    pub fn fp8_calibration(&self) -> Option<crate::engine::fp8_graph::ActCalibrator> {
        self.calib.clone()
    }

    /// Wall time of the reset that preceded the last request, in ms (it runs before the prefill
    /// timer starts, so it is not part of `ttft_ms`).
    pub fn last_reset_ms(&self) -> f64 {
        self.reset.last_ms()
    }

    /// Prefix reuse: the kept positions and what the requests so far took over (`None`: this
    /// load keeps none).
    pub fn prefix_stats(&self) -> Option<prefix_cache::PrefixStats> {
        self.prefix.enabled().then(|| self.prefix.stats())
    }

    /// Work for the time between two requests: copies what the device holds for its prompt
    /// into the host-RAM tier. `waiting` says how many requests wait for the card; the copy
    /// stops between pieces once one does and goes on at the next call. An error is a failed
    /// device copy: the entry it wrote is gone, the engine goes on.
    pub fn idle_work(&mut self, waiting: &dyn Fn() -> u64) {
        // [lanes] every lane's share of the tier, one after another
        if self.lanes.as_ref().is_some_and(|rt| rt.lanes() > 1) {
            return lanes_rt::idle_work(self, waiting);
        }
        self.idle_save(waiting);
    }

    /// Abandons pinned staging buffers, logprob ring, and vision host staging so `Drop` never
    /// frees memory an unconfirmed stream may still reference, and marks `dev` undrained.
    pub(super) fn preserve_resources_for_teardown(&mut self) {
        self.dev.mark_undrained();
        self.lp_ring.leak_for_device_teardown();
        self.stage_io.leak_for_device_teardown();
        self.rope.preserve_for_teardown();
        if let Some(rt) = self.moe_slots.as_mut() {
            rt.preserve_for_teardown();
        }
        if let Some(x) = self.xfer.as_mut() {
            x.preserve_for_teardown();
        }
        if let Some(v) = self.vision.as_mut() {
            v.preserve_for_teardown();
        }
    }

    /// The host-tier save of the active lane while the card is idle (`waiting`: requests that
    /// wait for the card; a save gives way to one).
    pub(super) fn idle_save(&mut self, waiting: &dyn Fn() -> u64) {
        if self.dev.is_undrained() || !self.host.as_ref().is_some_and(|t| t.has_unsaved()) {
            return;
        }
        let mut stop = || !crate::verified::hc_idle_may_run(waiting());
        // A client that sends its next request as soon as it has the answer (a tool loop) must
        // not find the card inside a copy: the save starts only once the card has been idle
        // for a moment, and a request that arrives before that takes the card at once.
        let t0 = Instant::now();
        while t0.elapsed() < host_tier::IDLE_GRACE {
            if stop() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let save_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            host_tier::save(self, &mut stop)
        }));
        match save_res {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => {
                eprintln!("[cache-ram] save failed: {e}");
                if self.dev.is_undrained() {
                    self.preserve_resources_for_teardown();
                }
            }
            Err(panic) => {
                if self.dev.sync_all().is_err() || self.dev.is_undrained() {
                    self.preserve_resources_for_teardown();
                }
                std::panic::resume_unwind(panic);
            }
        }
    }

    /// Before the card is released (idle release, another model, shutdown): everything the
    /// device holds for its prompt goes to the host-RAM tier, and every stream is drained.
    pub fn before_release(&mut self) {
        if !self.dev.is_undrained() {
            // [lanes] every lane's share of the tier
            let n = self.lanes.as_ref().map_or(1, |rt| rt.lanes());
            for lane in 0..n {
                if n > 1 {
                    lanes_rt::activate(self, lane);
                }
                if let Err(e) = host_tier::save(self, &mut || false) {
                    eprintln!("[cache-ram] save before the release failed: {e}");
                }
            }
        }
        if self.dev.sync_all().is_err() || self.dev.is_undrained() {
            self.preserve_resources_for_teardown();
        }
    }

    /// The host-RAM tier's measured rates, its sizes and what it did for the last request
    /// (`None`: this engine has none).
    pub fn host_tier_facts(&self) -> Option<host_tier::TierFacts> {
        self.host.as_ref().map(|t| t.facts())
    }

    /// Requests this engine runs at once (`--parallel`).
    pub fn lanes(&self) -> usize {
        self.lanes.as_ref().map_or(1, |rt| rt.lanes())
    }

    /// Whether this engine's vision path shares mutable decode RoPE tables across lanes.
    ///
    /// Returns `false` when no vision tower is loaded or when multi-lane per-lane decoder M-RoPE is
    /// enabled (`s{j}_rope_c` / `s{j}_rope_s`), allowing concurrent vision decode across lanes.
    pub fn vision_shares_decode_rope(&self) -> bool {
        crate::verified::ln_vision_shares_rope(
            self.vision.is_some(),
            self.lanes.as_ref().is_some_and(|rt| rt.per_lane_rope()),
        )
    }

    /// Serves the requests of `feed` in the engine's lanes (`lanes_rt`); an engine loaded with
    /// one lane runs them one at a time.
    pub fn serve_lanes(&mut self, feed: &mut dyn crate::engine::LaneFeed) -> Result<(), String> {
        if self.dev.is_undrained() || self.stage_io.is_empty() {
            return Err(
                "Qwen3 engine is poisoned after an unconfirmed stream drain; reload the model"
                    .into(),
            );
        }
        if self.lanes.is_some() {
            lanes_rt::serve(self, feed)
        } else {
            crate::engine::serve_lanes_serially(self, feed)
        }
    }

    pub(super) fn decode_recipes(&self) -> Vec<super::DecodeRecipe> {
        use super::DecodeRecipe::*;
        let mut jobs = Vec::new();
        let counts = crate::core::chunks::recipe_chunk_counts(self.max_chunks);
        for &nch in &counts {
            if !self.step_recipes.contains_key(&nch) {
                jobs.push(Plain(nch));
            }
            if self.samp.as_ref().is_some_and(|rt| !rt.has_step(nch)) {
                jobs.push(Sampled(nch));
            }
        }
        if let Some(rt) = &self.specdec {
            jobs.extend(rt.deferred_steps(self.max_chunks));
            jobs.extend(counts.iter().copied().filter(|&nch| rt.needs_draft_graph(nch)).map(QwenDraft));
        }
        if let Some(rt) = &self.lanes {
            jobs.extend(rt.deferred_steps(self.max_chunks));
        }
        jobs.sort_by_key(|job| match job {
            Plain(nch) | Sampled(nch) | Verify(_, nch, _) | Lane(_, nch, _) | LaneK0(_, nch, _) | QwenDraft(nch) => *nch,
            _ => unreachable!("a Qwen decode recipe"),
        });
        jobs
    }

    pub(super) fn prepare_decode_recipe(
        &self,
        job: &super::DecodeRecipe,
    ) -> Result<super::PreparedDecodeRecipe, String> {
        super::recipe_prepare::prepare(
            || self.describe_decode_recipe(job),
            &self.dev,
            &self.cache,
            &self.driver_version,
        )
    }

    fn describe_decode_recipe(&self, job: &super::DecodeRecipe) -> Result<GraphBuilder, String> {
        use super::DecodeRecipe::*;
        Ok(match *job {
            Plain(nch) => build_decode_step_graph(&self.spec, self.max_ctx, nch, &self.elf_hashes),
            Sampled(nch) => self.samp.as_ref().ok_or("no Qwen sampled decode recipe")?
                .step_graph(&self.spec, self.max_ctx, nch),
            QwenDraft(nch) => self.specdec.as_ref().and_then(|rt| rt.draft_graph(&self.spec, nch))
                .ok_or("no Qwen first-block drafter recipe")?,
            Verify(key, nch, sampled) => self
                .specdec
                .as_ref()
                .ok_or("no Qwen speculative decode recipe")?
                .lazy_step_graph(&self.spec, nch, key, sampled),
            Lane(ref rows, nch, sampled) => self
                .lanes
                .as_ref()
                .ok_or("no Qwen batched decode recipe")?
                .family
                .graph(&self.spec, self.max_ctx, &(rows.clone(), nch, sampled)),
            LaneK0(ref rows, nch, sampled) => self
                .lanes
                .as_ref()
                .and_then(|rt| rt.k0_family.as_ref().map(|f| (rt, f)))
                .ok_or("no Qwen K=0 fallback batched decode recipe")?
                .1
                .graph(&self.spec, self.max_ctx, &(rows.clone(), nch, sampled)),
            _ => return Err("invalid Qwen decode recipe key".into()),
        })
    }

    /// A recipe that was not ready when a request needed it: the request waited for it.
    fn note_late_recipe(&self, r: &CompiledRecipe, since: Instant) {
        if self.verbose {
            eprintln!(
                "[gaudium] recipe {} was not ready: the request waited {:.1} ms for it ({})",
                r.name,
                since.elapsed().as_secs_f64() * 1000.0,
                if r.from_cache {
                    "loaded from the recipe cache"
                } else {
                    "compiled"
                }
            );
        }
    }

    fn ensure_embed_recipe(&mut self, t: u64) -> Result<(), String> {
        if self.embed_recipes.contains_key(&t) {
            return Ok(());
        }
        let t0 = Instant::now();
        let gb = build_embed_graph(&self.spec, t);
        let mut r = gb
            .compile(
                Arc::clone(self.dev.api()),
                &self.cache,
                &self.driver_version,
            )
            .map_err(|e| format!("compile embed T={t}: {e}"))?;
        r.bind_shared_workspace(&self.dev)
            .map_err(|e| format!("bind embed T={t} ws: {e}"))?;
        self.note_late_recipe(&r, t0);
        self.embed_recipes.insert(t, r);
        Ok(())
    }

    /// Ensures the plain single-row decode step recipe (and its prepared launches) for `nch`
    /// chunks is loaded and bound to the shared workspace.
    pub(super) fn ensure_step_recipe(&mut self, nch: u64) -> Result<(), String> {
        if self.step_recipes.contains_key(&nch) {
            return Ok(());
        }
        let t0 = Instant::now();
        let gb = self.describe_decode_recipe(&super::DecodeRecipe::Plain(nch))?;
        let mut r = gb
            .compile(
                Arc::clone(self.dev.api()),
                &self.cache,
                &self.driver_version,
            )
            .map_err(|e| format!("compile decode step (chunks={nch}): {e}"))?;
        r.bind_shared_workspace(&self.dev)
            .map_err(|e| format!("bind decode step (chunks={nch}) ws: {e}"))?;
        let build_plain = |parity: usize| -> Result<PreparedLaunch, String> {
            let mut pool = self.step_base.clone();
            for (&l, st) in &self.gdn_state {
                pool.insert(format!("L{l}_S_in"), st.s[parity]);
                pool.insert(format!("L{l}_S_out"), st.s[1 - parity]);
                pool.insert(format!("L{l}_cs_in"), st.cs[parity]);
                pool.insert(format!("L{l}_cs_out"), st.cs[1 - parity]);
            }
            ins_rt::bind(&self.step_tap_names, &self.step_base, parity, false, &mut pool);
            let exact = select_exact_bindings(&r, &pool)?;
            r.prepare_launch(&exact)
                .map_err(|e| format!("prepare decode step launch (chunks={nch}, parity={parity}): {e}"))
        };
        let launches = [build_plain(0)?, build_plain(1)?];
        let mut fb: Option<[PreparedLaunch; 2]> = None;
        let mut fb_b: Option<[PreparedLaunch; 2]> = None;
        if self.step_k0_pipeline {
            let build_fb = |parity: usize, second: bool| -> Result<PreparedLaunch, String> {
                let mut pool = self.step_base.clone();
                for (&l, st) in &self.gdn_state {
                    pool.insert(format!("L{l}_S_in"), st.s[parity]);
                    pool.insert(format!("L{l}_S_out"), st.s[1 - parity]);
                    pool.insert(format!("L{l}_cs_in"), st.cs[parity]);
                    pool.insert(format!("L{l}_cs_out"), st.cs[1 - parity]);
                }
                if parity == 1 {
                    pool.insert("ids".to_string(), self.step_tokens);
                    pool.insert("tokens".to_string(), self.step_ids);
                    pool.insert("cursor".to_string(), self.step_cursor_b);
                }
                ins_rt::bind(&self.step_tap_names, &self.step_base, parity, second, &mut pool);
                let exact = select_exact_bindings(&r, &pool)?;
                r.prepare_launch(&exact).map_err(|e| {
                    format!("prepare enqueue-ahead decode step launch (chunks={nch}, parity={parity}): {e}")
                })
            };
            fb = Some([build_fb(0, false)?, build_fb(1, false)?]);
            if !self.step_tap_names.is_empty() {
                fb_b = Some([build_fb(0, true)?, build_fb(1, true)?]);
            }
        }
        self.note_late_recipe(&r, t0);
        self.step_launches.insert(nch, launches);
        if let Some(l) = fb {
            self.step_fb_launches.insert(nch, l);
        }
        if let Some(l) = fb_b {
            self.step_fb_launches_b.insert(nch, l);
        }
        self.step_recipes.insert(nch, r);
        Ok(())
    }

    fn ensure_attn_layer_recipe(&mut self, t: u64, nch: u64) -> Result<(), String> {
        if self.attn_layer_recipes.contains_key(&(t, nch)) {
            return Ok(());
        }
        let t0 = Instant::now();
        let gb = self
            .pf
            .attn_graph(&self.spec, t, self.max_ctx, nch, &self.elf_hashes);
        self.pf.register_attn(&gb, t, nch)?; // [prefill] scratch layout in the planned region
        let mut r = gb
            .compile(
                Arc::clone(self.dev.api()),
                &self.cache,
                &self.driver_version,
            )
            .map_err(|e| format!("compile attn layer T={t} C={nch}: {e}"))?;
        r.bind_shared_workspace(&self.dev)
            .map_err(|e| format!("bind attn layer T={t} C={nch} ws: {e}"))?;
        self.note_late_recipe(&r, t0);
        self.attn_layer_recipes.insert((t, nch), r);
        Ok(())
    }

    fn ensure_lin_layer_recipe(&mut self, t: u64) -> Result<(), String> {
        if self.lin_layer_recipes.contains_key(&t) {
            return Ok(());
        }
        let t0 = Instant::now();
        let gb = self.pf.lin_graph(&self.spec, t, &self.elf_hashes);
        self.pf.register_lin(&gb, t)?; // [prefill] scratch layout in the planned region
        let mut r = gb
            .compile(
                Arc::clone(self.dev.api()),
                &self.cache,
                &self.driver_version,
            )
            .map_err(|e| format!("compile lin layer T={t}: {e}"))?;
        r.bind_shared_workspace(&self.dev)
            .map_err(|e| format!("bind lin layer T={t} ws: {e}"))?;
        self.note_late_recipe(&r, t0);
        self.lin_layer_recipes.insert(t, r);
        Ok(())
    }

    /// Existing tile staging holds one aligned cursor tensor per in-flight slot. The first word
    /// is read by attention prep and softmax. The second tells the V kernel where to start.
    fn stage_prefill_cursor(&mut self, offset: usize, pos: usize, resume: usize) -> Result<(), String> {
        let first = crate::verified::prefill_v_first_chunk(
            !self.pf.vshadows.is_empty(),
            pos as u64,
            resume as u64,
            KV_CHUNK,
        );
        let pos = i32::try_from(pos).map_err(|_| "prefill cursor exceeds device range")?;
        let first = i32::try_from(first).map_err(|_| "prefill V chunk exceeds device range")?;
        let words = &mut self.stage_io.as_mut_slice()[offset..offset + 8];
        words[..4].copy_from_slice(&pos.to_le_bytes());
        words[4..].copy_from_slice(&first.to_le_bytes());
        Ok(())
    }

    fn write_step_inputs(&mut self, token_id: i32, cursor_val: i32) -> Result<(), String> {
        let buf = self.stage_io.as_mut_slice();
        buf[0..4].copy_from_slice(&token_id.to_le_bytes());
        buf[64..68].copy_from_slice(&cursor_val.to_le_bytes());
        self.dev
            .copy_h2d_pinned_batch_sync(
                &self.stage_io,
                &[(0, 4, self.step_ids), (64, 4, self.step_cursor)],
            )
            .map_err(|e| format!("write step inputs H2D: {e}"))
    }

    #[allow(dead_code)]
    fn write_i32_scalar(&mut self, hbm_addr: u64, val: i32) -> Result<(), String> {
        self.stage_io.as_mut_slice()[..4].copy_from_slice(&val.to_le_bytes());
        self.dev
            .copy_h2d_pinned_sync(&self.stage_io, 4, hbm_addr)
            .map_err(|e| format!("write i32 H2D: {e}"))
    }

    fn read_i32_scalar(&mut self, hbm_addr: u64) -> Result<i32, String> {
        self.dev
            .copy_d2h_pinned_sync(hbm_addr, &mut self.stage_io, 4)
            .map_err(|e| format!("read i32 D2H: {e}"))?;
        let b = &self.stage_io.as_slice()[..4];
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// `--circuit-breaker`: a logits row the host read, before its token is taken; a NaN or an
    /// infinity in it ends the request.
    fn breaker_logits(&self, row: &[u16], seq_pos: u32) -> Result<(), String> {
        crate::circuit_breaker::check_row(self.breaker.as_deref(), row, u64::from(seq_pos))
    }

    fn sample_from_logits(
        &mut self,
        logits_hbm: u64,
        params: &Qwen3GenParams,
        seq_pos: u32,
    ) -> Result<i32, String> {
        let vocab = self.spec.vocab as usize;
        let bytes = vocab * 2;
        self.dev
            .copy_d2h_pinned_sync(logits_hbm, &mut self.stage_io, bytes)
            .map_err(|e| format!("read logits D2H: {e}"))?;
        let raw = &self.stage_io.as_slice()[..bytes];
        let mut bf16 = Vec::with_capacity(vocab);
        for &ch in raw.as_chunks::<2>().0 {
            bf16.push(u16::from_le_bytes(ch));
        }
        self.breaker_logits(&bf16, seq_pos)?;
        let dev_sp = samp_rt::dev_params(params, self.spec.vocab);
        let res = sample_row(&bf16, &dev_sp, 0, seq_pos, true);
        Ok(res.token as i32)
    }

    /// Records the token a host-picked request continues with: in the penalty ledger, and in the
    /// grammar (which refuses a token it does not admit, a forced one included).
    fn commit_host_picked(&mut self, params: &Qwen3GenParams, tok: i32) -> Result<(), String> {
        self.pen.commit(&params.penalties, tok)?;
        if let Some(g) = self.gram.as_mut() {
            g.commit(tok)?;
        }
        Ok(())
    }

    /// The token of a penalised request at sequence index `n`: the readout row's logits read
    /// back, the request's penalties applied with its count ledger, then the sampler's host twin
    /// (greedy or sampled with the position's noise).
    fn pick_penalised(
        &mut self,
        logits_hbm: u64,
        params: &Qwen3GenParams,
        n: u32,
    ) -> Result<i32, String> {
        self.pick_penalised_classified(logits_hbm, params, n)
            .map_err(PrefillErr::into_message)
    }

    fn pick_penalised_classified(
        &mut self,
        logits_hbm: u64,
        params: &Qwen3GenParams,
        n: u32,
    ) -> Result<i32, PrefillErr> {
        let vocab = self.spec.vocab as usize;
        let bytes = vocab * 2;
        self.dev
            .copy_d2h_pinned_sync(logits_hbm, &mut self.stage_io, bytes)
            .map_err(|e| PrefillErr::Device(format!("read logits D2H: {e}")))?;
        let mut bf16: Vec<u16> = self.stage_io.as_slice()[..bytes]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        self.breaker_logits(&bf16, n)
            .map_err(PrefillErr::Device)?;
        let dev_sp = samp_rt::dev_params(params, self.spec.vocab);
        let mask = self
            .gram
            .as_mut()
            .map(|g| g.mask())
            .transpose()
            .map_err(PrefillErr::RequestLocal)?;
        let tok = crate::sampler_penalty::pick_masked(
            &params.penalties,
            &self.pen,
            &mut bf16,
            &dev_sp,
            n,
            mask.as_deref(),
        )
        .map_err(PrefillErr::RequestLocal)?;
        // the readout reports the distribution the token was drawn from: `pick_masked` leaves
        // the row penalised and masked (a token the grammar refuses at -inf), as it sampled it
        self.lp_pen_row = lp_rt::wanted(params).then_some(bf16);
        Ok(tok)
    }

    /// The token of a readout row: read from the card (greedy argmax, or the on-card sampler of
    /// a sampled request, which `sample_check` compares with the host twin), or sampled on the
    /// host when the engine has no on-card sampler. `n` = sequence index of the token.
    fn read_row_token(
        &mut self,
        params: &Qwen3GenParams,
        tokens_hbm: u64,
        logits_hbm: u64,
        n: u32,
    ) -> Result<i32, String> {
        self.read_row_token_classified(params, tokens_hbm, logits_hbm, n)
            .map_err(PrefillErr::into_message)
    }

    fn read_row_token_classified(
        &mut self,
        params: &Qwen3GenParams,
        tokens_hbm: u64,
        logits_hbm: u64,
        n: u32,
    ) -> Result<i32, PrefillErr> {
        if params.host_picked() {
            return self.pick_penalised_classified(logits_hbm, params, n);
        }
        if params.temperature > 0.0 && self.samp.is_none() {
            return self
                .sample_from_logits(logits_hbm, params, n)
                .map_err(PrefillErr::Device);
        }
        let tok = self.read_i32_scalar(tokens_hbm)?;
        if params.temperature > 0.0 && params.sample_check {
            samp_rt::check_row(self, logits_hbm, n, tok)?;
        }
        Ok(tok)
    }

    /// Runs full prefill + autoregressive decode for `prompt_ids`, invoking `on_token` for every
    /// generated token ID as soon as it is produced on the Gaudi 2 card.
    pub fn generate(
        &mut self,
        prompt_ids: &[i32],
        params: &Qwen3GenParams,
        on_token: impl FnMut(i32),
    ) -> Result<Qwen3GenReport, String> {
        self.generate_cancellable(prompt_ids, params, None, on_token)
    }

    /// Like `generate`, but checks `cancel` cleanly between prefill tiles and after each synced
    /// decode step so no Synapse launch is ever left queued on cancellation.
    pub fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &Qwen3GenParams,
        cancel: Option<&AtomicBool>,
        mut on_token: impl FnMut(i32),
    ) -> Result<Qwen3GenReport, String> {
        if self.dev.is_undrained() || self.stage_io.is_empty() {
            return Err(
                "Qwen3 engine is poisoned after an unconfirmed stream drain; reload the model"
                    .into(),
            );
        }
        if prompt_ids.is_empty() {
            return Err("prompt must contain at least 1 token".into());
        }
        crate::engine::teacher_force::check_forced_tokens(
            params.force_tokens.as_deref(),
            self.spec.vocab,
            params.temperature,
        )?;

        let mut budget = self
            .rope
            .admit(prompt_ids.len() as u64, params.max_new)
            .map_err(|e| format!("SequenceBudget rejected prompt/max_new: {e:?}"))?;

        let mut eos_ids = self.spec.eos_token_ids.clone();
        for &id in &params.extra_eos_ids {
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }
        let is_eos = |tok: i32| eos_ids.contains(&tok);
        // [moe] a failed slot cache ends the request at once: steps after the failure may have
        // read slots the host never filled, so none of their tokens is handed on
        let slots_failed = self.moe_slots.as_ref().map(|rt| rt.failed_flag());
        if slots_failed
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Acquire))
        {
            return Err(format!(
                "the MoE slot cache failed in an earlier request{}; reload the model",
                self.moe_slots
                    .as_ref()
                    .and_then(|rt| rt.take_fatal())
                    .map(|e| format!(" ({e})"))
                    .unwrap_or_default()
            ));
        }
        let is_failed = || {
            slots_failed
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Acquire))
        };
        // `--circuit-breaker`: the request's watcher; a request it ends stops as a cancelled one
        // does (after its last synced launch), and its tokens go through the loop detector
        self.breaker = crate::circuit_breaker::Breaker::begin();
        let breaker = self.breaker.clone();
        let is_cancelled = || {
            cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                || is_failed()
                || breaker.as_ref().is_some_and(|b| b.ended())
        };
        let mut watched = |tok: i32| {
            if !is_failed() && crate::circuit_breaker::passes(breaker.as_deref(), tok) {
                on_token(tok);
            }
        };
        let penalised = params.host_picked();
        self.pen = params.pen_begin(prompt_ids.len());
        self.gram = params
            .grammar
            .clone()
            .map(crate::grammar::constraint::Constraint::begin);

        // before the live readout and the MoE gates start this request: its one failure (a
        // `--tap-capture` write) then ends the request with nothing else begun
        ins_rt::begin_request(self, prompt_ids, params)?;
        let wprec = if self.spec.fp8_weights { "FP8" } else { "BF16" }; // [fp8 hook]
        let host_verified = self.specdec.as_ref().is_some_and(|sd| sd.verifies_host_picks());
        let method_label = if penalised && !(host_verified && params.recipe_drafter(true)) {
            k0_method_label(wprec, params)
        } else if let Some(sd) = self.specdec.as_ref().filter(|sd| params.recipe_drafter(sd.available(params))) {
            sd.method_label(params.temperature).replace(
                " BF16 ",
                if self.spec.fp8_weights {
                    " FP8 "
                } else {
                    " BF16 "
                },
            )
        } else if params.temperature > 0.0 {
            format!("K=0 {wprec} T={:.2}", params.temperature)
        } else {
            format!("K=0 {wprec} greedy")
        };
        self.live
            .begin_request(prompt_ids.len() as u64, &method_label, "");
        spec::readout::arm(self, params.temperature > 0.0); // [readout hook] step byte model
        self.live.prefill_progress(0);

        if let Some(rt) = &self.moe_slots {
            rt.set_busy(true); // [moe] serve the slot gates without pause
        }
        let run_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.run_generate_inner(
                prompt_ids,
                params,
                &mut budget,
                &is_eos,
                &is_cancelled,
                &mut watched,
            )
        }));
        let res = match run_res {
            Ok(r) => r,
            Err(panic) => {
                if let Some(rt) = &self.moe_slots {
                    rt.set_busy(false);
                }
                self.breaker = None;
                self.live.end_request();
                if self.dev.sync_all().is_err() || self.dev.is_undrained() {
                    self.preserve_resources_for_teardown();
                }
                std::panic::resume_unwind(panic);
            }
        };
        // [moe] a gate that gave up ran its layer on slots the host never filled
        let verbose = self.verbose;
        let res = match self.moe_slots.as_ref().map(|rt| {
            rt.set_busy(false);
            if verbose {
                eprintln!("[gaudium] {}", rt.report());
            }
            rt.take_fatal()
        }) {
            Some(Some(e)) => Err(e),
            _ => res,
        };
        let res = match (res, ins_rt::end_request_of(self, prompt_ids.len())) {
            (Ok(r), Err(e)) => Err(e).map(|()| r),
            (r, _) => r,
        };
        // a request the breaker ended fails with its reason; a failure it did not cause (a launch,
        // a grammar or a capture error, ...) is recorded as the guard's fault event
        let mut res = crate::circuit_breaker::settle(breaker.as_deref(), res);
        if res.is_err() || self.dev.is_undrained() {
            let drain_res = self.dev.sync_all();
            if drain_res.is_err() || self.dev.is_undrained() {
                self.preserve_resources_for_teardown();
            }
            res = match (res, drain_res) {
                (Err(e), Err(se)) => Err(format!("{e}; stream drain failed ({se})")),
                (Ok(_), Err(se)) => Err(format!("stream drain failed ({se})")),
                (Ok(_), Ok(())) if self.dev.is_undrained() => {
                    Err("Qwen3 engine is poisoned after an unconfirmed stream drain".into())
                }
                (r, Ok(())) => r,
            };
        }
        // the watcher is this request's only: the lane sessions' host-side row reads after it
        // must not see it (nor an end it reached)
        self.breaker = None;
        self.live.end_request();
        request_reset::end_request(self, prompt_ids.len() as u64, &res);
        // prefix reuse: what the request leaves for the next one (nothing after an error)
        let written_end = res.as_ref().map_or(0, |r| {
            request_reset::request_high_water(
                prompt_ids.len() as u64,
                r.generated_tokens.len() as u64,
                self.max_ctx,
            )
        });
        self.prefix.request_end(res.is_ok(), written_end);
        let (reused, common) = (self.prefix_plan.resume, self.prefix_plan.lcp);
        let tier_report = host_tier::end_request(self, &res, reused, written_end);
        let res = res.map(|mut r| {
            r.reused_tokens = reused;
            r.prefix_common = common;
            r.host_tier = tier_report;
            r.park = self.park.as_ref().map(|p| p.last());
            r
        });
        // [prefill] measurement of the half-layer recipe forms, once, after the first request
        if res.is_ok() && self.pf.opts.half_probe > 0 {
            let n = std::mem::take(&mut self.pf.opts.half_probe);
            if let Err(e) = halfprobe::run(self, n) {
                let drain_res = self.dev.sync_all();
                if drain_res.is_err() || self.dev.is_undrained() {
                    self.preserve_resources_for_teardown();
                }
                return Err(match drain_res {
                    Err(se) => format!("{e}; stream drain failed ({se})"),
                    Ok(()) => e,
                });
            }
        }
        res
    }

    /// The prefill of a request: the per-request reset, the prefix plan, the image tower, every
    /// prefill tile and the readout of the first token. `defer_one_row`: a one-row prompt is not
    /// run here (a lane runs it as its first decode step, `Prefilled::OneRow`).
    pub(super) fn run_prefill(
        &mut self,
        prompt_ids: &[i32],
        params: &Qwen3GenParams,
        budget: &mut SequenceBudget,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        defer_one_row: bool,
        on_cached: Option<&mut dyn FnMut(u64)>,
    ) -> Result<Prefilled, PrefillErr> {
        let mut run = match self.prefill_start(
            prompt_ids,
            params,
            budget,
            is_cancelled,
            defer_one_row,
            on_cached,
            None,
        )? {
            PrefillStart::Done(done) => return Ok(done),
            PrefillStart::Tiles(run) => run,
        };
        self.prefill_advance(&mut run, prompt_ids, is_cancelled, PrefillStep::Whole)?;
        self.prefill_end(run, prompt_ids, params)
    }

    /// The start of a request's prefill: the per-request reset, the prefix plan and the image
    /// tower, and a one-row prompt whole. `vis_prepared`: the request's images and prompt
    /// layout as [`Self::vision_prepare`] took them (`None`: taken here). No prompt tile runs:
    /// [`Self::prefill_advance`] runs them, [`Self::prefill_end`] reads the first token out.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_start(
        &mut self,
        prompt_ids: &[i32],
        params: &Qwen3GenParams,
        budget: &mut SequenceBudget,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        defer_one_row: bool,
        on_cached: Option<&mut dyn FnMut(u64)>,
        vis_prepared: Option<Option<(Vec<crate::vision::PreparedImage>, crate::vision::PromptLayout)>>,
    ) -> Result<PrefillStart, PrefillErr> {
        // (before the reset: whether it zeroes K/V rows decides what the request may take over)
        let rows_zeroed = self.reset.zeroes_rows();
        self.prefix_plan = prefix_cache::Plan::default();
        request_reset::begin_request(self, prompt_ids.len() as u64, budget.max_new())?;
        spec::begin_request(self, prompt_ids);
        prof_rt::begin_request(self);
        let gdn_parity: usize = 0;
        // A sampled request runs the sampled recipe families; its parameters go to the card now.
        // (a penalised request picks its tokens on the host: the on-card sampler applies none,
        // except to the unmasked rows a speculative step accepts drafts on before the host's
        // picks correct it, `SpecRuntime::verifies_host_picks`)
        let samp_on = params.temperature > 0.0
            && self.samp.is_some()
            && crate::verified::pen_path_allowed(
                params.host_picked(),
                self.specdec.as_ref().is_some_and(|sd| {
                    sd.verifies_host_picks() && sd.handles_sampled() && params.recipe_drafter(sd.available(params))
                }) && crate::circuit_breaker::fast_paths_kept(),
            );
        if let Some(s) = self.samp.as_mut() {
            s.reset_checks();
        }
        if samp_on {
            samp_rt::begin_request(self, params, prompt_ids.len())?;
        }
        // first-use recipe loads / compiles inside the time to first token
        let ttft_recipe_ms = 0.0f64;

        let t_prefill = Instant::now();
        // Image input: the prompt's layout first (the prefix plan compares its image runs).
        let vis_prepared = match vis_prepared {
            Some(v) => {
                // (as `vision_prepare` does: no earlier request's report or layout stays)
                self.vision_req.clear_published();
                v
            }
            None => self.vision_prepare(prompt_ids)?,
        };
        // Prefix reuse: where this prefill starts and which kept positions it reads and writes
        // (`engine/prefix_cache.rs`); a cold plan launches exactly what the engine always did.
        self.prefix_images = rope::positions_id(self.rope.form).into_iter().collect();
        if let Some((images, layout)) = vis_prepared.as_ref() {
            self.prefix_images.extend(prefix_cache::image_ids(images, layout));
        }
        let reuse = params.reuse();
        let reuse_wanted = params.cache_prompt
            && self.calib.is_none()
            && !self.pf.opts.profile
            && self.pf.opts.half_probe == 0;
        // Host tier: rows and state the card has lost come back from host memory first, when
        // that is faster than prefilling them (`engine/host_tier.rs`); the plan then finds them
        // as if they had never left.
        // Prefix parking first: the held prompt goes to a parking slot when this request drops
        // it (`engine/park_tier.rs`). The host tier then saves what it still has to and restores
        // only what lies past the position a parked prompt resumes this request from; when it
        // restored nothing, the parked prompt's start is copied back on the card.
        let park_offer = park_tier::begin_request(self, prompt_ids, reuse_wanted, rows_zeroed)?;
        if let Some(h) = self.host.as_mut() {
            h.set_park_offer(park_offer);
        }
        let restored = match host_tier::begin_request(self, prompt_ids, reuse_wanted, rows_zeroed)? {
            Some(shared) => Some(shared),
            None => park_tier::restore_request(self, prompt_ids, reuse_wanted, rows_zeroed)?,
        };
        // [lanes] then another lane's copy of the prompt's start, when it gives more (its rows
        // were written after this request's reset: none of them was zeroed)
        let (restored, plan_zeroed) =
            match lanes_rt::fork_prompt(self, prompt_ids, reuse_wanted, rows_zeroed)? {
                Some(shared) => (Some(shared), false),
                None => (restored, rows_zeroed),
            };
        self.prefix_plan = self.prefix.plan_from(
            prompt_ids,
            &self.prefix_images,
            reuse.only_if(reuse_wanted),
            plan_zeroed,
            restored,
        );
        let resume = self.prefix_plan.resume as usize;
        spec::set_context_floor(self, self.prefix_plan.ring_flo)?;
        if resume > 0 {
            self.live.set_cached(resume as u64);
            if let Some(f) = on_cached {
                f(resume as u64);
            }
        }
        if self.verbose && self.prefix.enabled() {
            eprintln!(
                "[gaudium] prefix reuse: {} of {} prompt rows taken over ({} rows equal the held prompt{}); this request keeps {} position(s); held now {:?}",
                resume,
                prompt_ids.len(),
                self.prefix_plan.lcp,
                if self.prefix_plan.cap < self.prefix_plan.lcp {
                    format!(", {} before the first image that differs", self.prefix_plan.cap)
                } else {
                    String::new()
                },
                self.prefix_plan.captures.len(),
                self.prefix.held_boundaries(),
            );
        }
        // Tower launches + this request's slot-indexed RoPE rows (inside TTFT). `None` for a
        // text-only request, which launches exactly what it did before.
        let (vis_layout, vis_cancelled) = self.vision_begin_request(
            vis_prepared,
            prompt_ids.len(),
            budget.max_new(),
            resume,
            is_cancelled,
        )?;
        if vis_cancelled {
            self.prefix
                .prefill_end(prompt_ids, &self.prefix_images, resume as u64);
            let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
            return Ok(PrefillStart::Done(Prefilled::Cancelled(cancelled_report(
                prompt_ids.len(),
                ttft_ms,
            ))));
        }
        let mut run = PrefillRun {
            t_prefill,
            samp_on,
            ttft_recipe_ms,
            resume,
            pos: resume,
            gdn_parity,
            last_tile_len: 0,
            wave_final_x: None,
            stopped_by_cancel: false,
            pf_launch: 0,
            vis_layout,
            wave_open: true,
            timers: prefill::TileTimers::default(),
            start_no: 0,
        };

        // ---- PREFILL PHASE ----
        if prompt_ids.len() == 1 && defer_one_row {
            // a one-row prompt runs as a decode step: nothing of it is a prefill tile's row
            self.prefix.prefill_end(prompt_ids, &self.prefix_images, 0);
            return Ok(PrefillStart::Done(Prefilled::OneRow {
                gdn_parity: run.gdn_parity,
                ttft_recipe_ms: run.ttft_recipe_ms,
            }));
        }
        if prompt_ids.len() == 1 {
            self.write_step_inputs(prompt_ids[0], 0)?;
            // a one-row prompt's step writes the tapped tensors and is no decode step
            ins_rt::stray(self);
            if self.lanes.is_some() {
                // [lanes] the active lane's caches and states, bound at the launch
                run.ttft_recipe_ms += lanes_rt::launch_one_row(self, run.gdn_parity, samp_on)?;
            } else if samp_on {
                run.ttft_recipe_ms += samp_rt::ensure_step(self, 1)?;
                samp_rt::launch_step(self, 1, run.gdn_parity)?;
            } else {
                self.step_recipes[&1]
                    .launch_prepared(&self.dev, &self.step_launches[&1][run.gdn_parity])
                    .map_err(|e| format!("launch step (prompt len 1): {e}"))?;
            }
            unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
                .map_err(|e| format!("sync compute (prompt len 1): {e}"))?;
            run.gdn_parity ^= 1;
            // a one-row prompt runs as a decode step: nothing of it is a prefill tile's row
            self.prefix.prefill_end(prompt_ids, &self.prefix_images, 0);
            let first_tok =
                self.read_row_token_classified(params, self.step_tokens, self.step_logits, 1)?;
            let first_logits_hbm = self.step_logits;
            return Ok(PrefillStart::Done(Prefilled::First(self.prefill_first(
                &run,
                prompt_ids.len(),
                first_tok,
                first_logits_hbm,
            ))));
        }
        self.pf.begin_request();
        self.prefill_starts += 1;
        run.start_no = self.prefill_starts;
        Ok(PrefillStart::Tiles(run))
    }

    /// Runs prompt tiles of `run`: every one left (`Whole`), or the next piece of a lane's
    /// slice. `Ok(true)`: tiles are left. Every tile ends synchronised; a cancelled request
    /// runs no further tile.
    pub(super) fn prefill_advance(
        &mut self,
        run: &mut PrefillRun,
        prompt_ids: &[i32],
        is_cancelled: &(dyn Fn() -> bool + Sync),
        step: PrefillStep,
    ) -> Result<bool, PrefillErr> {
        let has_gdn = !self.gdn_state.is_empty();
        // [prefill] the full tiles the verified schedule runs two in flight: all of them, or one
        // pair; the single-tile loop takes the rest (an odd full tile, the partial last tile)
        if run.wave_open && !run.stopped_by_cancel && step != PrefillStep::Tile {
            let max_tiles = (step == PrefillStep::Pair).then_some(2);
            let ran = wave_rt::run(
                self,
                prompt_ids,
                run.pos,
                run.gdn_parity,
                run.vis_layout.as_ref(),
                is_cancelled,
                &mut run.pf_launch,
                max_tiles,
            )?;
            match ran {
                Some(w) => {
                    run.pos += w.tiles * self.prefill_tile as usize;
                    ins_rt::prefill_rows(self, run.pos as u64);
                    // the wavefront synchronised: the positions its finished tiles wrote are held
                    self.prefix.tiles_done(
                        prompt_ids,
                        &self.prefix_images,
                        run.pos as u64 / self.prefill_tile.max(1),
                    );
                    if w.cancelled {
                        run.stopped_by_cancel = true;
                    } else {
                        run.last_tile_len = self.prefill_tile;
                        run.wave_final_x = Some(w.final_x);
                        // an even number of tiles leaves every recurrent state in the buffer it
                        // started from; an odd count would flip it like the single-tile loop does
                        if has_gdn && w.tiles % 2 == 1 {
                            run.gdn_parity ^= 1;
                        }
                    }
                    if step == PrefillStep::Pair {
                        return Ok(!run.stopped_by_cancel && run.pos < prompt_ids.len());
                    }
                }
                None => run.wave_open = false,
            }
            if step == PrefillStep::Whole {
                run.wave_open = false;
            }
        }

        // [moe hook] a load whose routed experts spill: full tiles run layer by layer in
        // super-tiles (every expert in no slot staged once per spilled layer and super-tile)
        if !run.stopped_by_cancel && step == PrefillStep::Whole {
            if let Some(end) = moe_rt::run_super(
                self,
                prompt_ids,
                run.pos,
                run.resume,
                &mut run.gdn_parity,
                run.vis_layout.as_ref(),
                is_cancelled,
                &mut run.pf_launch,
            )? {
                run.pos = end.pos;
                if end.cancelled {
                    run.stopped_by_cancel = true;
                }
                if end.tiles > 0 {
                    run.last_tile_len = self.prefill_tile;
                    run.wave_final_x = Some(end.final_x);
                }
            }
        }

        while run.pos < prompt_ids.len() && !run.stopped_by_cancel {
            if is_cancelled() {
                run.stopped_by_cancel = true;
                break;
            }
            self.prefill_one_tile(run, prompt_ids)?;
            if step != PrefillStep::Whole {
                break;
            }
        }
        Ok(!run.stopped_by_cancel && run.pos < prompt_ids.len())
    }

    /// The single-tile loop's tile at `run.pos`: its recipes, ids, launches and drafter
    /// context pass, synchronised.
    fn prefill_one_tile(&mut self, run: &mut PrefillRun, prompt_ids: &[i32]) -> Result<(), PrefillErr> {
        let mut pos = run.pos;
        let resume = run.resume;
        let mut gdn_parity = run.gdn_parity;
        let mut ttft_recipe_ms = run.ttft_recipe_ms;
        let mut pf_launch = run.pf_launch;
        let vis_layout = &run.vis_layout;
        let n_layers = self.spec.n_layers as usize;
        let has_gdn = !self.gdn_state.is_empty();
        let pf_profile = self.pf.opts.profile;
        // `tile_len` prompt rows run as a tile of `width` rows: a padded last tile's rows past
        // the prompt's end are computed and never read (`q3_tile_at`)
        let (tile_len, width, nch) = q3_tile_at(
            pos as u64,
            (prompt_ids.len() - pos) as u64,
            self.prefill_tile,
            self.max_ctx,
            self.max_chunks,
            self.pf_pads,
        );

        let t_recipes = Instant::now();
        self.ensure_embed_recipe(width)?;
        self.ensure_attn_layer_recipe(width, nch)?;
        if has_gdn {
            self.ensure_lin_layer_recipe(width)?;
        }
        moe_rt::ensure(self, width)?; // [moe hook] routed-experts recipe of the tile
        ttft_recipe_ms += t_recipes.elapsed().as_secs_f64() * 1000.0;

        // the state buffers of this tile's recurrent layers (a tile at a kept position
        // reads or writes that position's slot), resolved before its first launch
        let tile_idx = pos as u64 / self.prefill_tile.max(1);
        let mut tile_state: BTreeMap<usize, prefix_cache::StateIo> = BTreeMap::new();
        for (&l, st) in &self.gdn_state {
            tile_state.insert(
                l,
                prefix_cache::state_io(
                    st,
                    &self.prefix_slots,
                    &self.prefix_plan,
                    self.prefill_tile,
                    l,
                    tile_idx,
                    gdn_parity,
                )?,
            );
        }

        let t_tile = prefill::now();
        let tile_bytes = (width as usize) * 4;
        // (padded rows repeat the prompt's last id)
        let ids = &prompt_ids[pos..pos + tile_len as usize];
        let pad_id = ids[ids.len() - 1];
        for k in 0..width as usize {
            let id = ids.get(k).copied().unwrap_or(pad_id);
            self.stage_io.as_mut_slice()[k * 4..k * 4 + 4]
                .copy_from_slice(&id.to_le_bytes());
        }
        // the tile's ids, its cursor and its valid rows (`pf_rows`: the DeltaNet kernels stop
        // there) in one synchronised upload
        let cur_off = tile_bytes.next_multiple_of(64);
        self.stage_prefill_cursor(cur_off, pos, resume)?;
        let rows_off = cur_off + 64;
        stage_pf_rows(&mut self.stage_io.as_mut_slice()[rows_off..rows_off + 8], tile_len)?;
        self.dev
            .copy_h2d_pinned_batch_sync(
                &self.stage_io,
                &[
                    (0, tile_bytes, self.pf_ids),
                    (cur_off, 8, self.pf_cursor),
                    (rows_off, 8, self.pf_cursor + PF_ROWS_OFF),
                ],
            )
            .map_err(|e| format!("upload prefill ids / cursor: {e}"))?;
        self.pf.timers.upload_ms += prefill::ms_since(t_tile);
        let t_submit = prefill::now();
        // profile runs: device time of one launch, by synchronising right after it
        let prof = |dev: &HpuDevice, t0: std::time::Instant| -> Result<f64, String> {
            unsafe { dev.sync_stream(dev.compute_stream()) }
                .map_err(|e| format!("sync prefill profile: {e}"))?;
            Ok(prefill::ms_since(t0))
        };

        // Launch embed(tile_len) -> pf_x0
        let mut emb_pool = BTreeMap::new();
        emb_pool.insert("embed_table".to_string(), self.weights_addr["embed_table"]);
        emb_pool.insert("ids".to_string(), self.pf_ids);
        emb_pool.insert("x0".to_string(), self.pf_x0);
        let emb_recipe = &self.embed_recipes[&width];
        let emb_bind = select_exact_bindings(emb_recipe, &emb_pool)?;
        let t_l = prefill::now();
        prof_rt::before_prefill_launch(&mut self.prof, &self.dev, pf_launch)?;
        pf_launch += 1;
        emb_recipe
            .launch_checked(&self.dev, &emb_bind)
            .map_err(|e| format!("launch embed T={width}: {e}"))?;
        if pf_profile {
            let ms = prof(&self.dev, t_l)?;
            self.pf.timers.class(&format!("embed T{width}"), ms);
        }
        if let Some(layout) = vis_layout.as_ref() {
            // image-pad rows of this tile take the tower's embeddings (device copy)
            self.vision_splice_tile(layout, pos, tile_len as usize, self.pf_x0)?;
        }

        // Prepare reusable pools for attention & linear layers
        // [moe hook] routed form: where this tile's layer recipes leave their scratch
        let (rx_attn_scratch, rx_lin_scratch) =
            (self.pf.attn_pool(width, nch), self.pf.lin_pool(width));
        let attn_recipe = &self.attn_layer_recipes[&(width, nch)];
        let mut apool = self.pf.attn_pool(width, nch);
        apool.insert("cursor".to_string(), self.pf_cursor);
        apool.insert("rope_c".to_string(), self.weights_addr["rope_c"]);
        apool.insert("rope_s".to_string(), self.weights_addr["rope_s"]);
        if let Some(&ones) = self.weights_addr.get("norm_ones") {
            apool.insert("norm_ones".to_string(), ones);
        }

        let mut lpool = BTreeMap::new();
        if has_gdn {
            lpool = self.pf.lin_pool(width);
            lpool.insert("zero_slot".to_string(), self.weights_addr["zero_slot"]);
            lpool.insert("pf_rows".to_string(), self.pf_cursor + PF_ROWS_OFF);
            if let Some(&ones) = self.weights_addr.get("norm_ones") {
                lpool.insert("norm_ones".to_string(), ones);
            }
        }

        for l in 0..n_layers {
            let (xin, xout) = if l % 2 == 0 {
                (self.pf_x0, self.pf_x1)
            } else {
                (self.pf_x1, self.pf_x0)
            };
            let (xin, xout) = match &self.specdec {
                Some(sd) => sd.prefill_io(l, xin, xout),
                None => (xin, xout),
            };

            if self.spec.is_full_attention_layer(l) {
                if let Some(&addr) = self.pf.vshadows.get(&l) {
                    apool.insert("L_vnat8".to_string(), addr);
                }
                apool.insert("x_in".to_string(), xin);
                apool.insert("L_out".to_string(), xout);
                for suffix in [
                    "w_in", "w_post", "W_qg", "W_k", "W_v", "qn_w", "kn_w", "W_o",
                    "W_gate", "W_up", "W_down",
                ] {
                    let real_key = format!("L{l}_{suffix}");
                    apool.insert(format!("L_{suffix}"), self.weights_addr[&real_key]);
                }
                apool.insert(
                    "L_kcache".to_string(),
                    self.kv_addr[&format!("L{l}_kcache")].0,
                );
                apool.insert(
                    "L_vcache".to_string(),
                    self.kv_addr[&format!("L{l}_vcache")].0,
                );
                if let Some(&(a, _)) = self.kv_addr.get(&format!("L{l}_vscale")) {
                    apool.insert("L_vscale".to_string(), a);
                }
                // [moe/fp8 hook] router, FP8 weight scales, site cast scales of layer l
                crate::engine::moe::bind_ext_layer_weights(
                    &self.weights_addr,
                    l,
                    &mut apool,
                );
                let abind = select_exact_bindings(attn_recipe, &apool)?;
                let t_l = prefill::now();
                prof_rt::before_prefill_launch(&mut self.prof, &self.dev, pf_launch)?;
                pf_launch += 1;
                attn_recipe.launch_checked(&self.dev, &abind).map_err(|e| {
                    format!("launch prefill attn layer {l} T={width}: {e}")
                })?;
                if pf_profile {
                    let ms = prof(&self.dev, t_l)?;
                    self.pf
                        .timers
                        .class(&format!("attn T{width} C{nch}"), ms);
                }
            } else {
                let lin_recipe = &self.lin_layer_recipes[&width];
                lpool.insert("x_in".to_string(), xin);
                lpool.insert("L_out".to_string(), xout);
                for suffix in [
                    "w_in", "w_post", "W_qkvz", "W_ba", "conv_w", "conv_b", "A_log",
                    "dt_bias", "norm_w", "W_o", "W_gate", "W_up", "W_down",
                ] {
                    let real_key = format!("L{l}_{suffix}");
                    lpool.insert(format!("L_{suffix}"), self.weights_addr[&real_key]);
                }
                let io = tile_state[&l];
                lpool.insert("L_S_in".to_string(), io.s_in);
                lpool.insert("L_S_out".to_string(), io.s_out);
                lpool.insert("L_cs_in".to_string(), io.cs_in);
                lpool.insert("L_cs_out".to_string(), io.cs_out);
                // [moe/fp8 hook] router, FP8 weight scales, site cast scales of layer l
                crate::engine::moe::bind_ext_layer_weights(
                    &self.weights_addr,
                    l,
                    &mut lpool,
                );
                let lbind = select_exact_bindings(lin_recipe, &lpool)?;
                let t_l = prefill::now();
                prof_rt::before_prefill_launch(&mut self.prof, &self.dev, pf_launch)?;
                pf_launch += 1;
                lin_recipe.launch_checked(&self.dev, &lbind).map_err(|e| {
                    format!("launch prefill lin layer {l} T={width}: {e}")
                })?;
                if pf_profile {
                    let ms = prof(&self.dev, t_l)?;
                    self.pf.timers.class(&format!("lin T{width}"), ms);
                }
            }
            // [moe hook] routed form: this layer's routed experts and tail -> xout
            self.moe_rx.launch_layer(
                &self.dev,
                &self.spec,
                self.moe_slots.as_mut(),
                if self.spec.is_full_attention_layer(l) {
                    &rx_attn_scratch
                } else {
                    &rx_lin_scratch
                },
                &self.weights_addr,
                self.prefill_tile,
                l,
                tile_len,
                width,
                xout,
            )?;
            // [fp8 hook] calibration load: read back this layer's GEMM input sites
            if let Some(cal) = self.calib.as_mut() {
                unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
                    .map_err(|e| format!("sync calibration layer {l}: {e}"))?;
                let scratch = if self.spec.is_full_attention_layer(l) {
                    &apool
                } else {
                    &lpool
                };
                crate::engine::fp8_graph::calibrate_layer(
                    cal, &self.dev, &self.spec, scratch, l, tile_len,
                )?;
            }
        }

        if self.specdec.is_some() {
            let t_l = prefill::now();
            // (the drafter's context rows of a padded tile's rows past the prompt's end are
            // written past it too, and written again before any read)
            spec::prefill_tile_hook(self, pos as u64, width)?;
            if pf_profile {
                let ms = prof(&self.dev, t_l)?;
                self.pf.timers.class("drafter context", ms);
            }
        }
        self.pf.timers.submit_ms += prefill::ms_since(t_submit);
        let t_wait = prefill::now();
        unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
            .map_err(|e| format!("sync prefill tile at pos={pos}: {e}"))?;
        self.pf.timers.wait_ms += prefill::ms_since(t_wait);
        self.pf.timers.tiles += 1;
        self.pf.timers.launches += n_layers as u64 + 1;
        if has_gdn {
            gdn_parity ^= 1;
        }
        pos += tile_len as usize;
        ins_rt::prefill_rows(self, pos as u64);
        // synchronised: a whole tile's end is a position the next request can resume at
        if tile_len == self.prefill_tile {
            self.prefix.tiles_done(
                prompt_ids,
                &self.prefix_images,
                pos as u64 / self.prefill_tile.max(1),
            );
        }
        self.live.prefill_tile(
            pos as u64,
            n_layers as u64 + 1,
            (width << 16) | nch,
            || {
                // [prefill] the byte model of the tile forms actually launched
                let attn = (self.spec.n_full_attention_layers() > 0).then(|| {
                    self.pf
                        .attn_graph(&self.spec, width, self.max_ctx, nch, &[])
                });
                let lin = has_gdn.then(|| self.pf.lin_graph(&self.spec, width, &[]));
                qwen3_traffic::prefill_tile_of(
                    &self.spec,
                    tile_len,
                    nch,
                    attn.as_ref(),
                    lin.as_ref(),
                )
            },
        );
        run.pos = pos;
        run.gdn_parity = gdn_parity;
        // (the tile's output rows are the single-tile loop's buffers)
        run.wave_final_x = None;
        run.last_tile_len = tile_len;
        run.ttft_recipe_ms = ttft_recipe_ms;
        run.pf_launch = pf_launch;
        Ok(())
    }

    /// The end of a prefill whose tiles all ran (or that was cancelled between two of them): the
    /// rows it holds, and the readout of the last prompt row's token.
    pub(super) fn prefill_end(
        &mut self,
        run: PrefillRun,
        prompt_ids: &[i32],
        params: &Qwen3GenParams,
    ) -> Result<Prefilled, PrefillErr> {
        let n_layers = self.spec.n_layers as usize;
        let samp_on = run.samp_on;
        let (wave_final_x, last_tile_len) = (run.wave_final_x, run.last_tile_len);
        prof_rt::end_prefill(&mut self.prof, &self.dev, run.pf_launch)?;
        // rows [0, pos) are this prompt's now (all of it, or the tiles a cancelled prefill
        // finished); positions whose tile did not finish are dropped
        self.prefix
            .prefill_end(prompt_ids, &self.prefix_images, run.pos as u64);
        if run.stopped_by_cancel {
            let ttft_ms = run.t_prefill.elapsed().as_secs_f64() * 1000.0;
            return Ok(Prefilled::Cancelled(cancelled_report(prompt_ids.len(), ttft_ms)));
        }

        // Launch shared head_T1 directly on the last prompt token's hidden row!
        let final_x_base = match wave_final_x {
            // the prompt ended on a tile of the wavefront: its rows, on its buffer set
            Some(x) => x,
            None if n_layers.is_multiple_of(2) => self.pf_x0,
            None => self.pf_x1,
        };
        let last_row_addr = final_x_base + (last_tile_len - 1) * self.spec.hidden * 2;

        let mut hpool = BTreeMap::new();
        for (k, &v) in &self.head_scratch {
            hpool.insert(k.clone(), v);
        }
        hpool.insert("x_in".to_string(), last_row_addr);
        hpool.insert("w_final".to_string(), self.weights_addr["w_final"]);
        if let Some(&ones) = self.weights_addr.get("norm_ones") {
            hpool.insert("norm_ones".to_string(), ones);
        }
        for &lm_w in crate::engine::lm_head::device_tensors(&self.spec) {
            hpool.insert(lm_w.to_string(), self.weights_addr[lm_w]);
        }
        if samp_on {
            for (name, _) in crate::engine::sampler::sampler_param_specs() {
                hpool.insert(name.to_string(), self.weights_addr[name]);
            }
        }

        // a sampled request reads out through the sampled head (same buffers, the on-card
        // sampler at sequence index `prompt_len` in place of the argmax)
        let head = match self.samp.as_ref().filter(|_| samp_on) {
            Some(s) => s.head(),
            None => &self.head_t1,
        };
        let hbind = select_exact_bindings(head, &hpool)?;
        head.launch_checked(&self.dev, &hbind)
            .map_err(|e| format!("launch head_T1: {e}"))?;
        unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
            .map_err(|e| format!("sync head_T1: {e}"))?;

        let first_tok = self.read_row_token_classified(
            params,
            self.head_scratch["tokens"],
            self.head_scratch["logits"],
            prompt_ids.len() as u32,
        )?;
        let first_logits_hbm = self.head_scratch["logits"];
        Ok(Prefilled::First(self.prefill_first(
            &run,
            prompt_ids.len(),
            first_tok,
            first_logits_hbm,
        )))
    }

    /// What a prefill that read `first_tok` out hands the decode.
    fn prefill_first(
        &mut self,
        run: &PrefillRun,
        prompt_len: usize,
        first_tok: i32,
        first_logits_hbm: u64,
    ) -> PrefillFirst {
        let ttft_ms = run.t_prefill.elapsed().as_secs_f64() * 1000.0;
        // rows this request prefilled (a resumed prefill takes the rest over)
        let prefilled = prompt_len - run.resume.min(prompt_len);
        let prefill_tok_s = (prefilled as f64) / (ttft_ms / 1000.0).max(1e-9);
        if prompt_len > 1 {
            self.pf.report(prefilled, ttft_ms); // [prefill] profile / stats runs only
        }
        PrefillFirst {
            first_tok,
            first_logits_hbm,
            ttft_ms,
            prefill_tok_s,
            ttft_recipe_ms: run.ttft_recipe_ms,
            gdn_parity: run.gdn_parity,
            samp_on: run.samp_on,
        }
    }

    /// [lanes] Another lane's work may run on the card after this slice of `run`: the prefill
    /// timers wait in `run`.
    pub(super) fn prefill_suspend(&mut self, run: &mut PrefillRun) {
        run.timers = std::mem::take(&mut self.pf.timers);
    }

    /// [lanes] The next slice of `run`, for `prompt_ids` and `params`: its timers back, and,
    /// when another request's prefill started meanwhile, the request state that start replaced
    /// (the drafter's prompt and history, the prompt layout of its context pass, the on-card
    /// sampler's parameters of the readout).
    pub(super) fn prefill_resume(
        &mut self,
        run: &mut PrefillRun,
        prompt_ids: &[i32],
        params: &Qwen3GenParams,
    ) -> Result<(), String> {
        self.pf.timers = std::mem::take(&mut run.timers);
        if self.prefill_starts == run.start_no {
            return Ok(());
        }
        spec::begin_request(self, prompt_ids);
        self.vision_req.last_layout = run.vis_layout.clone();
        if run.samp_on {
            samp_rt::begin_request(self, params, prompt_ids.len())?;
        }
        self.prefill_starts += 1;
        run.start_no = self.prefill_starts;
        Ok(())
    }

    fn run_generate_inner(
        &mut self,
        prompt_ids: &[i32],
        params: &Qwen3GenParams,
        budget: &mut SequenceBudget,
        is_eos: &impl Fn(i32) -> bool,
        is_cancelled: &(impl Fn() -> bool + Sync),
        on_token: &mut impl FnMut(i32),
    ) -> Result<Qwen3GenReport, String> {
        let pf = match self
            .run_prefill(prompt_ids, params, budget, is_cancelled, false, None)
            .map_err(PrefillErr::into_message)?
        {
            Prefilled::First(f) => f,
            Prefilled::Cancelled(rep) => return Ok(rep),
            Prefilled::OneRow { .. } => {
                return Err("internal: a deferred one-row prompt outside a lane".into())
            }
        };
        let PrefillFirst {
            first_tok,
            first_logits_hbm,
            ttft_ms,
            prefill_tok_s,
            ttft_recipe_ms,
            mut gdn_parity,
            samp_on,
        } = pf;
        let mut generated = Vec::with_capacity(budget.max_new() as usize);
        let mut stopped_by_eos = false;
        let mut stopped_by_cancel = false;
        let mut forks: Vec<ForkRecord> = Vec::new();
        let first_tok = self.apply_force(params, 0, first_tok, first_logits_hbm, &mut forks)?;
        ins_rt::prefill_rows(self, prompt_ids.len() as u64);

        let penalised = params.host_picked();
        if budget.remaining() > 0 && !is_cancelled() {
            // the token generation continues with (a forced one too) passes the emission check
            if penalised {
                self.commit_host_picked(params, first_tok)?;
            }
            budget.record_emitted(1);
            generated.push(first_tok);
            self.live.first_token(Some(ttft_ms), 1);
            let lp = lp_rt::row_now(self, first_logits_hbm, first_tok, params)?;
            lp_rt::push(params, lp);
            on_token(first_tok);
            if params.stop_on_eos && is_eos(first_tok) {
                stopped_by_eos = true;
            }
        } else if is_cancelled() {
            stopped_by_cancel = true;
        }

        // ---- SPECULATIVE DECODE PHASE (requests of an engine loaded with `--spec`) ----
        if params.recipe_drafter(
            self.specdec
                .as_ref()
                .is_some_and(|sd| sd.available(params) && (params.temperature <= 0.0 || sd.handles_sampled())),
        )
            // a circuit breaker with nudges keeps its requests in the plain loop
            && crate::circuit_breaker::fast_paths_kept()
            // the verify picks its tokens on the card, without the penalties, unless its rows go
            // to the host's per-position pick (`SpecRuntime::verifies_host_picks`)
            && crate::verified::pen_path_allowed(
                penalised,
                self.specdec.as_ref().is_some_and(|sd| sd.verifies_host_picks()),
            )
            // a path without a readout is never taken by a request that asks for logprobs
            && crate::verified::lp_path_keeps(
                lp_rt::wanted(params),
                self.specdec.as_ref().is_some_and(|sd| sd.has_logprob_readout()),
            )
            && !stopped_by_eos
            && !stopped_by_cancel
            && !generated.is_empty()
        {
            let method = self
                .specdec
                .as_ref()
                .map(|sd| {
                    sd.method_label(params.temperature).replace(
                        " BF16 ",
                        if self.spec.fp8_weights {
                            " FP8 "
                        } else {
                            " BF16 "
                        },
                    )
                })
                .unwrap_or_default();
            let out = spec::decode(
                self,
                prompt_ids.len(),
                params,
                budget,
                is_eos,
                is_cancelled,
                on_token,
                &mut generated,
                gdn_parity,
            )?;
            let launches = out.stats.launches;
            let (sample_check_rows, sample_check_mismatches) =
                self.samp.as_ref().map_or((0, 0), |s| {
                    (s.check_rows + s.walk_rows, s.check_bad + s.walk_bad)
                });
            return Ok(Qwen3GenReport {
                sample_check_rows,
                sample_check_mismatches,
                shortlist_rows: 0,
                full_rows: 0,
                ttft_recipe_ms,
                prompt_tokens: prompt_ids.len(),
                generated_tokens: generated,
                ttft_ms,
                prefill_tok_s,
                decode_ms: out.decode_ms,
                decode_tok_s: if out.decode_tokens > 0 {
                    out.decode_tokens as f64 / (out.decode_ms / 1000.0).max(1e-9)
                } else {
                    0.0
                },
                ms_per_step: if launches > 0 {
                    out.decode_ms / launches as f64
                } else {
                    0.0
                },
                stopped_by_eos: out.stopped_by_eos,
                stopped_by_cancel: out.stopped_by_cancel,
                forks,
                teacher_nll_sum: 0.0,
                teacher_nll_count: 0,
                launches,
                tokens_per_launch: if launches > 0 {
                    out.decode_tokens as f64 / launches as f64
                } else {
                    0.0
                },
                method,
                accept_per_pos: out.stats.accept_per_pos(),
                drafted: out.stats.widths.iter().map(|(k, n)| k * n).sum(),
                draft_accepted: out
                    .stats
                    .accept_hist
                    .iter()
                    .enumerate()
                    .map(|(a, n)| a as u64 * n)
                    .sum(),
                // set by the caller from the request's prefix plan
                reused_tokens: 0,
                prefix_common: 0,
                host_tier: None,
                park: None,
            });
        }

        // ---- DECODE PHASE (1 monolithic synLaunch per token, ping-pong GDN parity!) ----
        let t_decode = Instant::now();
        let mut cur_tok = first_tok;
        let mut decode_steps = 0usize;
        // [step] requests whose tokens the card picks decode enqueue-ahead (same recipes, token
        // fed back on the card)
        let mut piped_ms: Option<f64> = None;
        if k0pipe::usable(self, params, samp_on)
            && crate::circuit_breaker::fast_paths_kept()
            // (the token is fed back on the card, without the penalties)
            && crate::verified::pen_path_allowed(penalised, false)
            && !stopped_by_eos
            && !stopped_by_cancel
            && budget.remaining() > 0
        {
            let out = k0pipe::decode(
                self,
                prompt_ids.len(),
                params,
                budget,
                is_eos,
                is_cancelled,
                on_token,
                &mut generated,
                gdn_parity,
                first_tok,
                samp_on,
            )?;
            decode_steps = out.steps;
            stopped_by_eos = out.eos;
            stopped_by_cancel = out.cancel;
            piped_ms = Some(out.decode_ms);
        }

        while piped_ms.is_none() && !stopped_by_eos && !stopped_by_cancel && budget.remaining() > 0
        {
            if is_cancelled() {
                stopped_by_cancel = true;
                break;
            }
            let cursor_val = (prompt_ids.len() + decode_steps) as u64;
            let nch = chunks_for(cursor_val + 1, self.max_chunks) as usize;
            prof_rt::before_launch(self, decode_steps as u64, 0)?;

            self.write_step_inputs(cur_tok, cursor_val as i32)?;

            if samp_on {
                samp_rt::ensure_step(self, nch as u64)?;
            }
            self.live.launch_begin_with(nch as u64, || {
                qwen3_traffic::decode_step(&self.spec, self.max_ctx, nch as u64)
            });
            // [taps] counted before it is submitted
            let tap_launch;
            if samp_on {
                tap_launch = ins_rt::launch(self, false, gdn_parity);
                samp_rt::launch_step(self, nch as u64, gdn_parity).map_err(|e| {
                    format!("decode step {decode_steps} (cursor={cursor_val}): {e}")
                })?;
            } else {
                self.ensure_step_recipe(nch as u64)?;
                tap_launch = ins_rt::launch(self, false, gdn_parity);
                self.step_recipes[&(nch as u64)]
                    .launch_prepared(&self.dev, &self.step_launches[&(nch as u64)][gdn_parity])
                    .map_err(|e| {
                        format!("launch decode step {decode_steps} (cursor={cursor_val}): {e}")
                    })?;
            }
            self.live.launch_submitted();
            unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
                .map_err(|e| format!("sync decode step {decode_steps}: {e}"))?;
            gdn_parity ^= 1;

            // the row at `cursor_val` yields the token at sequence index `cursor_val + 1`;
            // after a circuit breaker's nudge the host samples it, hotter
            // (not with the on-card sampler, whose parameters are on the card)
            let nudges = self.breaker.as_ref().map_or(0, |b| b.nudges());
            let next_tok = if nudges > 0 && !samp_on {
                let mut p = params.clone();
                let (t, r) = crate::circuit_breaker::nudged(p.temperature, p.penalties.repetition, nudges);
                p.temperature = t;
                if penalised {
                    p.penalties.repetition = r;
                    self.pick_penalised(self.step_logits, &p, cursor_val as u32 + 1)?
                } else {
                    self.sample_from_logits(self.step_logits, &p, cursor_val as u32 + 1)?
                }
            } else {
                self.read_row_token(
                    params,
                    self.step_tokens,
                    self.step_logits,
                    cursor_val as u32 + 1,
                )?
            };

            let next_tok = self.apply_force(
                params,
                generated.len(),
                next_tok,
                self.step_logits,
                &mut forks,
            )?;

            let step_logits = self.step_logits;
            let lp = lp_rt::row_now(self, step_logits, next_tok, params)?;
            // step taps: this step's row
            {
                let top1 = lp.as_ref().map_or(f32::NAN, |e| e.logprob as f32);
                ins_rt::step(self, ins_rt::Path::K0, tap_launch, 1, &[0], cursor_val, 1, &[cur_tok], &[next_tok], &[top1])?;
            }
            decode_steps += 1;
            if penalised {
                self.commit_host_picked(params, next_tok)?;
            }
            budget.record_emitted(1);
            generated.push(next_tok);
            self.live.step(1, 0, 0);
            lp_rt::push(params, lp);
            on_token(next_tok);
            cur_tok = next_tok;

            if params.stop_on_eos && is_eos(next_tok) {
                stopped_by_eos = true;
            }
        }

        let decode_ms = piped_ms.unwrap_or_else(|| t_decode.elapsed().as_secs_f64() * 1000.0);
        if let Some(g) = self.gram.take() {
            eprintln!(
                "[grammar] {}: {} masks built in {:.1} ms (at most {} steps each), {} served from the cache ({} KiB held, emptied {} times), {} decode steps in {:.1} ms",
                g.label(),
                g.stats.masks_built,
                g.stats.mask_ms,
                g.stats.mask_work_max,
                g.stats.cache_hits,
                g.cache_bytes() >> 10,
                g.stats.cache_clears,
                decode_steps,
                decode_ms
            );
        }
        if piped_ms.is_none() {
            prof_rt::end_request(self, decode_steps as u64)?;
        }
        let decode_tok_s = if decode_steps > 0 {
            (decode_steps as f64) / (decode_ms / 1000.0).max(1e-9)
        } else {
            0.0
        };
        let ms_per_step = if decode_steps > 0 {
            decode_ms / (decode_steps as f64)
        } else {
            0.0
        };

        Ok(Qwen3GenReport {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated,
            ttft_ms,
            prefill_tok_s,
            decode_ms,
            decode_tok_s,
            ms_per_step,
            stopped_by_eos,
            stopped_by_cancel,
            forks,
            launches: decode_steps as u64,
            tokens_per_launch: if decode_steps > 0 { 1.0 } else { 0.0 },
            method: k0_method_label(
                if self.spec.fp8_weights { "FP8" } else { "BF16" },
                params,
            ),
            accept_per_pos: Vec::new(),
            sample_check_rows: self.samp.as_ref().map_or(0, |s| s.check_rows),
            sample_check_mismatches: self.samp.as_ref().map_or(0, |s| s.check_bad),
            ttft_recipe_ms,
            ..Qwen3GenReport::default()
        })
    }

    /// Under teacher forcing, compares the engine's greedy token at generated position `pos`
    /// with the forced one, records a fork (with both logits) when they differ, and returns the
    /// token generation continues with.
    fn apply_force(
        &mut self,
        params: &Qwen3GenParams,
        pos: usize,
        engine_tok: i32,
        logits_hbm: u64,
        forks: &mut Vec<ForkRecord>,
    ) -> Result<i32, String> {
        let Some(forced) = params
            .force_tokens
            .as_ref()
            .and_then(|f| f.get(pos).copied())
        else {
            return Ok(engine_tok);
        };
        if forced == engine_tok {
            return Ok(engine_tok);
        }
        let vocab = self.spec.vocab as usize;
        self.dev
            .copy_d2h_pinned_sync(logits_hbm, &mut self.stage_io, vocab * 2)
            .map_err(|e| format!("read logits D2H (fork trace): {e}"))?;
        let raw = self.stage_io.as_slice();
        let logit_of = |tok: i32| -> f32 {
            let i = tok as usize;
            if tok < 0 || i >= vocab {
                return f32::NAN;
            }
            crate::fp8::bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]))
        };
        forks.push(ForkRecord {
            pos,
            engine_token: engine_tok,
            forced_token: forced,
            engine_logit: logit_of(engine_tok),
            forced_logit: logit_of(forced),
        });
        Ok(forced)
    }
}

pub(crate) use super::graph_shared::select_exact_bindings;

/// Host-only itemised device-memory report and verified plan total of a Qwen3 / Qwen3.5 / Qwen3.8
/// configuration (without opening the card).
pub(crate) fn q3_align256(n: u64) -> u64 {
    align_up(n.max(256), 256)
}

/// Persistent tensor specs collected from the decode step and readout graphs, plus MoE and
/// step-tap buffers. Shared between `Qwen3Engine::load_inner` and host-only plan reporting.
struct Qwen3BaseSpecs {
    weight_specs: BTreeMap<String, u64>,
    kv_specs: BTreeMap<String, u64>,
    step_act_specs: BTreeMap<String, u64>,
    head_act_specs: BTreeMap<String, u64>,
    tap_lens: ins_rt::CoreRead,
}

impl Qwen3BaseSpecs {
    fn collect(
        spec: &ModelSpec,
        head_gb: &GraphBuilder,
        step_gb: &GraphBuilder,
        moe_plan: Option<&crate::engine::moe_slots::SlotPlan>,
        moe_pack: Option<&crate::engine::moe_pack::PackPlan>,
        super_tile: u64,
        tap_want: Option<&ins_rt::Want>,
    ) -> Result<Self, String> {
        let has_gdn = spec.n_linear_layers() > 0;
        let mut weight_specs: BTreeMap<String, u64> = BTreeMap::new();
        let mut kv_specs: BTreeMap<String, u64> = BTreeMap::new();
        let mut step_act_specs: BTreeMap<String, u64> = BTreeMap::new();

        for (name, _dt, _dims, bytes) in step_gb.persistent_tensor_specs() {
            if name.ends_with("_EGATE") {
                continue; // [moe] the gate blocks live in one region (below)
            }
            if is_kv_tensor(&name) {
                kv_specs.insert(name, bytes);
            } else if is_gdn_state_tensor(&name) {
                // Allocated as ping-pong pairs in `gdn_state` below!
                continue;
            } else if is_weight_or_table(&name) {
                weight_specs.insert(name, bytes);
            } else {
                step_act_specs.insert(name, bytes);
            }
        }
        // request sampler parameters (written per sampled request; a few bytes)
        for (name, bytes) in crate::engine::sampler::sampler_param_specs() {
            step_act_specs.insert(name.to_string(), bytes);
        }
        // [step] second cursor buffer of the enqueue-ahead K=0 decode
        step_act_specs.insert("cursor_b".to_string(), 4);
        // [moe] the slot cache: every spilled layer's gate block in one region (the host reads
        // them in one copy) and the prefill's staging tensors
        if let Some(p) = moe_plan {
            let n_spilled = p.spilled_layers().len();
            weight_specs.insert(
                MOE_GATE_REGION.to_string(),
                crate::engine::moe_slots::SlotRt::gate_region_bytes(spec, n_spilled),
            );
            let (_, x) = spec.moe_slots.spill(spec.n_experts).unwrap_or((0, 0));
            // (codes for packed slots)
            let (k12, k3) = if moe_pack.is_some() { ("EQ12", "EQ3") } else { ("EW12", "EW3") };
            weight_specs.insert(format!("{}{k12}", crate::engine::moe::STAGE_PFX), x * p.e12);
            weight_specs.insert(format!("{}{k3}", crate::engine::moe::STAGE_PFX), x * p.e3);
        }
        // [moe] the packed or AutoRound tier: one layer's experts in BF16 for the prefill, and
        // the identity table its whole-layer expansion reads
        if let Some(p) = moe_pack {
            let x = crate::engine::moe_pack::stage_count(spec);
            let (e12, e3) = crate::engine::moe_slots::expert_bytes(spec);
            weight_specs.insert(format!("{}EW12", crate::engine::moe::STAGE_PFX), x * e12);
            weight_specs.insert(format!("{}EW3", crate::engine::moe::STAGE_PFX), x * e3);
            weight_specs.insert(crate::engine::moe_pack::SRC_ALL.to_string(), spec.n_experts * 4);
            debug_assert!(p.layers() > 0);
        } else if spec.autoround_plan.is_some() {
            let (e12, e3) = crate::engine::moe_slots::expert_bytes(spec);
            let ne = spec.n_experts;
            weight_specs.insert(format!("{}EW12", crate::engine::moe::STAGE_PFX), ne * e12);
            weight_specs.insert(format!("{}EW3", crate::engine::moe::STAGE_PFX), ne * e3);
            weight_specs.insert(crate::engine::moe_pack::SRC_ALL.to_string(), ne * 4);
        }
        // [moe] the super-tile prefill's buffers (tile parts of the widest tile candidate)
        let n_spilled = moe_plan.map_or(0, |p| p.spilled_layers().len()) as u64;
        for (name, bytes) in moe_rt::super_specs(spec, super_tile, n_spilled)? {
            step_act_specs.insert(name, bytes);
        }
        // step taps: the tapped tensors' further buffers and the radar's summaries, each with
        // the room to lie in one address window of the NIC cores
        let tap_lens = match tap_want {
            Some(w) => crate::engine::insight::plan(w, &ins_rt::tap_model(spec, kv8::trunk_dtype(spec)), &mut step_act_specs, true)?,
            None => ins_rt::CoreRead::new(),
        };
        if !spec.norm_plus1 {
            weight_specs
                .entry("norm_ones".to_string())
                .or_insert(spec.hidden * 2);
        }
        weight_specs
            .entry("w_final".to_string())
            .or_insert(spec.hidden * 2);
        if has_gdn {
            weight_specs.entry("zero_slot".to_string()).or_insert(4);
        }

        let mut head_act_specs: BTreeMap<String, u64> = BTreeMap::new();
        for (name, _dt, _dims, bytes) in head_gb.persistent_tensor_specs() {
            if name == "x_in" || is_weight_or_table(&name) {
                continue;
            }
            head_act_specs.insert(name, bytes);
        }

        Ok(Self {
            weight_specs,
            kv_specs,
            step_act_specs,
            head_act_specs,
            tap_lens,
        })
    }
}

/// Fixed (pre-settle) arena byte totals for one Qwen3 / Qwen3.5 / Qwen3.8 load.
struct Qwen3FixedPlan {
    weights_bytes: u64,
    s_one_bytes: u64,
    cs_one_bytes: u64,
    n_lin: u64,
    gdn_slots: u64,
    s_ring_bytes: u64,
    cs_ring_bytes: u64,
    gdn_state_bytes: u64,
    lane_bytes: u64,
    kv_all: u64,
    pf_x_bytes: u64,
    pf_ids_bytes: u64,
    pf_cursor_bytes: u64,
    pf_wave_bytes: u64,
    act_fixed_bytes: u64,
    rope_table_bytes: u64,
    lane_rope_bytes: u64,
    spec_bytes: [u64; 3],
    spec_shared: u64,
    pfx_slot_bytes: u64,
    n_lanes: usize,
}

impl Qwen3FixedPlan {
    #[allow(clippy::too_many_arguments)]
    fn new(
        spec: &ModelSpec,
        weight_specs: &BTreeMap<String, u64>,
        kv_specs: &BTreeMap<String, u64>,
        head_act_specs: &BTreeMap<String, u64>,
        step_act_specs: &BTreeMap<String, u64>,
        prefill_tile: u64,
        n_lanes: usize,
        gdn_slots: u64,
        gdn_state_slots: u64,
        spec_lane_bufs: &[(String, u64)],
        lane_act_bytes: u64,
        rope_table_bytes: u64,
        per_lane_rope: bool,
        vis_weights_bytes: u64,
        vis_act_bytes: u64,
        pf_wave_bytes: u64,
        spec_bytes: [u64; 3],
        spec_shared: u64,
    ) -> Self {
        let has_gdn = spec.n_linear_layers() > 0;
        let weights_bytes: u64 =
            weight_specs.values().map(|&b| q3_align256(b)).sum::<u64>() + vis_weights_bytes;

        let s_one_bytes = if has_gdn {
            64 * 256 * spec.gdn_v_heads * 4
        } else {
            0
        };
        let cs_one_bytes = if has_gdn {
            spec.gdn_qkv_dim() * 3 * 4
        } else {
            0
        };
        let n_lin = spec.n_linear_layers() as u64;
        // [step] the replay form of the verify rows keeps one recurrent state per buffer
        let s_ring_bytes = s_one_bytes * gdn_state_slots;
        let cs_ring_bytes = cs_one_bytes * gdn_slots;
        let gdn_state_bytes =
            n_lin * (2 * q3_align256(s_ring_bytes) + 2 * q3_align256(cs_ring_bytes));
        let kv_bytes: u64 =
            kv_specs.values().map(|&b| q3_align256(b)).sum::<u64>() + gdn_state_bytes;
        // (each buffer as the arena allocates it: the verified rule of the lanes' step buffers)
        let spec_lane_bytes: u64 = spec_lane_bufs
            .iter()
            .fold(0, |acc, (_, b)| crate::verified::ln_lane_bufs_add(acc, *b));
        let lane_bytes = kv_bytes + spec_lane_bytes;
        let kv_all =
            crate::verified::ln_lane_arena_bytes(kv_bytes, spec_lane_bytes, n_lanes as u64);

        let pf_x_bytes = q3_align256(spec.hidden * prefill_tile * 2);
        let pf_ids_bytes = q3_align256(prefill_tile * 4);
        let pf_cursor_bytes = 256u64;
        let lane_rope_bytes =
            crate::verified::ln_lane_rope_bytes(per_lane_rope, rope_table_bytes, n_lanes as u64);
        let act_fixed_bytes: u64 = pf_x_bytes * 2
            + pf_ids_bytes
            + pf_cursor_bytes
            + pf_wave_bytes
            + head_act_specs.values().map(|&b| q3_align256(b)).sum::<u64>()
            + step_act_specs.values().map(|&b| q3_align256(b)).sum::<u64>()
            + vis_act_bytes
            + lane_act_bytes
            + lane_rope_bytes;
        let pfx_slot_bytes = n_lin * (q3_align256(s_one_bytes) + q3_align256(cs_one_bytes));

        Self {
            weights_bytes,
            s_one_bytes,
            cs_one_bytes,
            n_lin,
            gdn_slots,
            s_ring_bytes,
            cs_ring_bytes,
            gdn_state_bytes,
            lane_bytes,
            kv_all,
            pf_x_bytes,
            pf_ids_bytes,
            pf_cursor_bytes,
            pf_wave_bytes,
            act_fixed_bytes,
            rope_table_bytes,
            lane_rope_bytes,
            spec_bytes,
            spec_shared,
            pfx_slot_bytes,
            n_lanes,
        }
    }

    /// Bytes outside the prefill scratch arena and shared workspace, for `pf.settle`.
    fn other_for_settle(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.kv_all)
            .saturating_add(self.act_fixed_bytes)
            .saturating_add(self.spec_bytes.iter().sum())
    }

    /// Incorporates the settled prefill scratch region, shared workspace, and profiler buffer.
    fn with_prefill_and_ws(
        self,
        raw_pf_scratch_bytes: u64,
        max_ws: u64,
        prof_bytes: u64,
    ) -> Qwen3BasePlan {
        let pf_scratch_bytes =
            q3_align256(crate::verified::ds_shared_scratch(raw_pf_scratch_bytes, self.spec_shared));
        let act_bytes_pre_vshadow = self.act_fixed_bytes + pf_scratch_bytes;
        let ws_bytes = q3_align256(max_ws.max(MIN_SHARED_WORKSPACE_BYTES));
        let base_total = self
            .weights_bytes
            .saturating_add(self.kv_all)
            .saturating_add(act_bytes_pre_vshadow)
            .saturating_add(ws_bytes)
            .saturating_add(prof_bytes)
            .saturating_add(self.spec_bytes.iter().sum());
        Qwen3BasePlan {
            fixed: self,
            pf_scratch_bytes,
            act_bytes_pre_vshadow,
            ws_bytes,
            prof_bytes,
            base_total,
        }
    }
}

/// Plan after prefill scratch and workspace are known, before prefix reuse, parking, and retained V.
struct Qwen3BasePlan {
    fixed: Qwen3FixedPlan,
    pf_scratch_bytes: u64,
    act_bytes_pre_vshadow: u64,
    ws_bytes: u64,
    prof_bytes: u64,
    base_total: u64,
}

impl Qwen3BasePlan {
    #[allow(clippy::too_many_arguments)]
    fn finalize(
        self,
        spec: &ModelSpec,
        pf: &prefill::TileRt,
        prefill_tile: u64,
        max_ctx: u64,
        max_chunks: u64,
        elf_hashes: &[(String, String)],
        pfx_granted: u64,
        park_bytes: u64,
        usable: u64,
    ) -> Result<Qwen3HbmPlan, String> {
        let lanes_u = self.fixed.n_lanes as u64;
        let pfx_bytes =
            crate::verified::ln_lane_pfx_bytes(pfx_granted, self.fixed.pfx_slot_bytes, lanes_u);
        let kv_arena_bytes = crate::verified::ln_kv_arena_total(self.fixed.kv_all, pfx_bytes);
        let committed = self
            .base_total
            .saturating_add(pfx_bytes)
            .saturating_add(park_bytes);
        // Read the real maximum-context graph: only the FP8 PV path declares a prepared V tensor.
        // Each retained allocation follows the same alignment as the regular scratch binding.
        let vshadow_layers: Vec<usize> = (0..spec.n_layers as usize)
            .filter(|&l| spec.is_full_attention_layer(l))
            .collect();
        let (vshadow_stride, vshadow_bytes) = if vshadow_layers.is_empty() {
            (0, 0)
        } else {
            let graph = pf.attn_graph(spec, prefill_tile, max_ctx, max_chunks, elf_hashes);
            prefill::retained_v_storage(&graph, vshadow_layers.len() as u64, committed, usable)
        };
        let planned_total = committed
            .checked_add(vshadow_bytes)
            .ok_or("retained V total overflows")?;
        let act_bytes = self
            .act_bytes_pre_vshadow
            .checked_add(vshadow_bytes)
            .ok_or("retained V arena overflows")?;
        Ok(Qwen3HbmPlan {
            base: self,
            pfx_granted,
            pfx_bytes,
            kv_arena_bytes,
            park_bytes,
            vshadow_layers,
            vshadow_stride,
            vshadow_bytes,
            planned_total,
            act_bytes,
        })
    }
}

/// Complete device-memory plan of one Qwen3 / Qwen3.5 / Qwen3.8 load, shared by production
/// loading and host-only report verification.
struct Qwen3HbmPlan {
    base: Qwen3BasePlan,
    pfx_granted: u64,
    pfx_bytes: u64,
    kv_arena_bytes: u64,
    park_bytes: u64,
    vshadow_layers: Vec<usize>,
    vshadow_stride: u64,
    vshadow_bytes: u64,
    planned_total: u64,
    act_bytes: u64,
}

impl Qwen3HbmPlan {
    #[allow(clippy::too_many_arguments)]
    fn build_mem_report(
        &self,
        spec: &ModelSpec,
        weight_specs: &BTreeMap<String, u64>,
        kv_specs: &BTreeMap<String, u64>,
        head_act_specs: &BTreeMap<String, u64>,
        step_act_specs: &BTreeMap<String, u64>,
        spec_lane_bufs: &[(String, u64)],
        pf: &prefill::TileRt,
        prefill_tile: u64,
        max_ctx: u64,
        max_chunks: u64,
        lane_plan: Option<&lanes_rt::LanePlan>,
        park_plan: Option<&park_tier::ParkPlan>,
        vision: Option<&crate::vision::vit::VisionTower>,
        specdec: Option<&spec::SpecRuntime>,
        plan_only: bool,
        model_name: &str,
        drafter_method: Option<&str>,
    ) -> crate::engine::mem_report::MemReport {
        use crate::engine::mem_report::{qwen3_weight_part, MemReport};
        let fixed = &self.base.fixed;
        let n_lanes = fixed.n_lanes;
        let lanes_u = n_lanes as u64;
        let pf_scratch_bytes = self.base.pf_scratch_bytes;
        let mut r = MemReport::new();
        r.add_classified_map(HbmCat::CatWeights, weight_specs, qwen3_weight_part);
        // [lanes] every lane's caches and rings (lane 0 first)
        for _ in 0..n_lanes {
            r.add_map(HbmCat::CatKv, kv_specs, |_| "kv-target");
            r.add(
                HbmCat::CatCheckpoints,
                "rings",
                "DeltaNet state rings",
                fixed.n_lin * 2 * q3_align256(fixed.s_ring_bytes),
            );
            r.add(
                HbmCat::CatCheckpoints,
                "conv-rings",
                "DeltaNet conv-state rings",
                fixed.n_lin * 2 * q3_align256(fixed.cs_ring_bytes),
            );
        }
        for _ in 1..n_lanes {
            for (name, bytes) in spec_lane_bufs {
                r.add(HbmCat::CatKv, "kv-drafter-lanes", name, q3_align256(*bytes));
            }
        }
        if let Some(lp) = lane_plan {
            r.add_map(HbmCat::CatOther, &lp.act_specs, |n| crate::engine::mem_report::tap_part(n).unwrap_or("lanes"));
            r.add(HbmCat::CatOther, "lanes", "step inputs and outputs", lp.io_bytes);
            r.set_source(
                "lanes",
                format!(
                    "{n_lanes} lanes: the batched decode step's buffers ({n_lanes} slots at {max_ctx} tokens)"
                ),
            );
        }
        if fixed.lane_rope_bytes > 0 {
            let each = crate::verified::ln_lane_buf_bytes(fixed.rope_table_bytes);
            for j in 1..n_lanes {
                for kind in ["rope_c", "rope_s"] {
                    let name = format!("s{j}_{kind}");
                    r.add_classified(
                        HbmCat::CatOther,
                        crate::engine::mem_report::qwen3_lane_rope_part(&name),
                        &name,
                        each,
                    );
                }
            }
            if lane_plan.is_none() {
                r.set_source(
                    "lanes",
                    format!("{n_lanes} lanes: per-lane decoder M-RoPE tables"),
                );
            }
        }
        for _ in 0..self.pfx_granted * lanes_u {
            r.add(
                HbmCat::CatCheckpoints,
                "prefix",
                "kept position: DeltaNet state",
                fixed.n_lin * q3_align256(fixed.s_one_bytes),
            );
            r.add(
                HbmCat::CatCheckpoints,
                "prefix",
                "kept position: DeltaNet conv state",
                fixed.n_lin * q3_align256(fixed.cs_one_bytes),
            );
        }
        if let Some(pp) = park_plan {
            r.add(
                HbmCat::CatCheckpoints,
                "park",
                "parked prompts: K/V rows, state and drafter rings",
                self.park_bytes,
            );
            r.set_source(
                "park",
                format!(
                    "prefix parking: {} slot(s) of {} rows for prompts another conversation pushed off the lane",
                    pp.slots,
                    pp.slot_rows()
                ),
            );
        }
        if self.pfx_granted > 0 {
            r.set_source(
                "prefix",
                format!(
                    "prefix reuse: the recurrent state at {} kept positions of the previous prompt{}",
                    self.pfx_granted,
                    if plan_only {
                        " (asked for; a load keeps as many as fit beside the rest)"
                    } else {
                        ""
                    }
                ),
            );
        }
        // the prefill region, as the buffers of the tile recipe that needs the most of it
        // (every tile recipe lays its scratch out in this one region)
        let arena_items = pf.plan_items(spec, prefill_tile, max_ctx, max_chunks);
        let arena_sum: u64 = arena_items.iter().map(|x| x.1).sum();
        if arena_sum > 0 && arena_sum <= pf_scratch_bytes {
            for (name, bytes) in &arena_items {
                r.add(HbmCat::CatScratch, "arena", name, *bytes);
            }
            r.add(
                HbmCat::CatScratch,
                "arena",
                "unused by the largest recipe",
                pf_scratch_bytes - arena_sum,
            );
        } else {
            r.add(HbmCat::CatScratch, "arena", "arena", pf_scratch_bytes);
        }
        r.set_source(
            "arena",
            format!(
                "prefill scratch of a {prefill_tile}-row tile at {max_ctx} tokens, shared by every tile recipe{}",
                if fixed.spec_shared > 0 {
                    " and by the speculative steps' verify scores and P"
                } else {
                    ""
                }
            ),
        );
        r.add(HbmCat::CatOther, "prefill", "tile rows x2", fixed.pf_x_bytes * 2);
        r.add(HbmCat::CatOther, "prefill", "tile ids", fixed.pf_ids_bytes);
        r.add(HbmCat::CatOther, "prefill", "tile cursor", fixed.pf_cursor_bytes);
        if self.vshadow_bytes > 0 {
            for _ in &self.vshadow_layers {
                r.add(
                    HbmCat::CatOther,
                    "prefill",
                    "prepared V retained by layer",
                    self.vshadow_stride,
                );
            }
        }
        r.add(
            HbmCat::CatOther,
            "prefill",
            "second tile set (two tiles in flight)",
            fixed.pf_wave_bytes,
        );
        r.add_map(HbmCat::CatOther, head_act_specs, |_| "activations");
        r.add_map(HbmCat::CatOther, step_act_specs, crate::engine::mem_report::step_act_part);
        r.add(
            HbmCat::CatOther,
            "workspace",
            "shared recipe workspace",
            self.base.ws_bytes,
        );
        r.add(
            HbmCat::CatOther,
            "profile",
            "profiler trace buffer",
            self.base.prof_bytes,
        );
        if let Some(v) = vision {
            r.add_vision_tower(v);
        }
        let trunk_kv = kv8::trunk_dtype(spec);
        let kv_pair_b = crate::core::kv_cache::k_row_bytes(1, spec.head_dim, trunk_kv)
            .saturating_add(crate::core::kv_cache::v_code_row_bytes(1, spec.head_dim, trunk_kv))
            .saturating_add(crate::core::kv_cache::v_scale_row_bytes(1, spec.head_dim, trunk_kv));
        r.set_source(
            "target",
            format!(
                "{model_name}, {} weights, {} K/V ({kv_pair_b} B/pos/head)",
                if spec.fp8_weights { "FP8" } else { "BF16" },
                crate::core::kv_cache::kv_dtype_name(trunk_kv).to_ascii_uppercase(),
            ),
        );
        r.set_source(
            "activations",
            format!(
                "single-row decode step and readout: scores and P of every attention layer at {max_ctx} tokens, state checkpoints"
            ),
        );
        if let Some(sd) = specdec {
            r.set_source(
                "verify",
                if fixed.spec_shared > 0 {
                    format!(
                        "verify rows of the speculative step at {max_ctx} tokens; the scores and P of every attention layer ({:.2} GiB) are in the prefill scratch region",
                        fixed.spec_shared as f64 / (1u64 << 30) as f64
                    )
                } else {
                    format!(
                        "verify rows of the speculative step: scores and P of every attention layer at {max_ctx} tokens"
                    )
                },
            );
            let [w, kv, acts] = sd.planned_maps();
            r.add_map(HbmCat::CatWeights, w, |_| "drafter");
            r.add_map(HbmCat::CatKv, kv, |_| "kv-drafter");
            r.add_map(
                HbmCat::CatOther,
                acts,
                crate::engine::mem_report::spec_act_part,
            );
            if let Some(method) = drafter_method {
                r.set_source("drafter", format!("{method} drafter"));
            }
        }
        r
    }
}

/// Host-only itemised device-memory report and verified plan total of a Qwen3 / Qwen3.5 / Qwen3.8
/// configuration, constructed through the production planning and report-building path (including
/// the prefill scratch arena, wavefront buffers, and MoE super-tile buffers).
pub fn hbm_plan_report(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    hbm_plan_report_with(spec, max_ctx, prefill_tile, None, 0, 0, 1)
}

/// Constructs an itemised [`MemReport`] and planned total for a multi-lane Qwen3/Qwen3.5 load
/// carrying a [`VisionTower`], including per-lane decoder M-RoPE HBM tables (`s{j}_rope_c` /
/// `s{j}_rope_s`).
pub fn hbm_plan_report_vision_lanes(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
    vision: &crate::vision::vit::VisionTower,
    n_lanes: usize,
) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    hbm_plan_report_with(spec, max_ctx, prefill_tile, Some(vision), 0, 0, n_lanes)
}

fn hbm_plan_report_with(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
    vision: Option<&crate::vision::vit::VisionTower>,
    pfx_granted: u64,
    usable: u64,
    n_lanes: usize,
) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    let n_lanes = n_lanes.max(1);
    let max_ctx = align_up(max_ctx.max(KV_CHUNK), KV_CHUNK);
    let max_chunks = max_ctx / KV_CHUNK;
    let mut pf_opts = prefill::PrefillOpts::default();
    if prefill_tile < prefill::TILE_MAX {
        pf_opts.tile = prefill_tile.max(1);
    }
    let mut pf = prefill::TileRt::for_plan(pf_opts, spec, max_ctx);
    let prefill_tile = pf.tile();
    pf.set_wave_taps(if spec.is_moe() { None } else { Some(0) });

    let head_gb = build_head_t1_graph(spec);
    let step_gb = build_decode_step_graph(spec, max_ctx, max_chunks, &[]);
    let base_specs =
        Qwen3BaseSpecs::collect(spec, &head_gb, &step_gb, None, None, prefill_tile, None)?;
    let (vis_weights_bytes, vis_act_bytes) = vision.map_or((0, 0), |v| {
        (v.hbm_weights_bytes(), v.hbm_act_bytes())
    });
    let rope_table_bytes = base_specs.weight_specs.get("rope_c").copied().unwrap_or(0);
    let two_forms = rope::RopePlan::new(&spec.rope_facts(), rope::RopeScaling::Auto)?.two_forms(max_ctx);
    let per_lane_rope =
        use_per_lane_rope(n_lanes, vision.is_some() || two_forms, rope_table_bytes > 0);
    let lane_plan = (n_lanes > 1).then(|| {
        lanes_rt::LanePlan::host_plan(
            n_lanes,
            spec,
            max_ctx,
            max_chunks,
            lanes_rt::LaneFamily::K0 {
                hashes: Vec::new(),
                per_lane_rope,
            },
            false,
            &|name| base_specs.weight_specs.contains_key(name) || is_weight_or_table(name),
        )
    });
    let fixed = Qwen3FixedPlan::new(
        spec,
        &base_specs.weight_specs,
        &base_specs.kv_specs,
        &base_specs.head_act_specs,
        &base_specs.step_act_specs,
        prefill_tile,
        n_lanes,
        1,
        1,
        &[],
        lane_plan.as_ref().map_or(0, |p| p.act_bytes()),
        rope_table_bytes,
        per_lane_rope,
        vis_weights_bytes,
        vis_act_bytes,
        q3_align256(pf.wave_buf_bytes(spec, prefill_tile)),
        [0; 3],
        0,
    );
    let raw_pf_scratch = pf.plan_bytes(spec, prefill_tile, max_ctx, max_chunks);
    let base_plan = fixed.with_prefill_and_ws(raw_pf_scratch, MIN_SHARED_WORKSPACE_BYTES, 0);
    let plan = base_plan.finalize(
        spec,
        &pf,
        prefill_tile,
        max_ctx,
        max_chunks,
        &[],
        pfx_granted,
        0,
        usable,
    )?;
    let report = plan.build_mem_report(
        spec,
        &base_specs.weight_specs,
        &base_specs.kv_specs,
        &base_specs.head_act_specs,
        &base_specs.step_act_specs,
        &[],
        &pf,
        prefill_tile,
        max_ctx,
        max_chunks,
        lane_plan.as_ref(),
        None,
        vision,
        None,
        usable == 0,
        &format!("{:?}", spec.family),
        None,
    );
    Ok((report, plan.planned_total))
}

pub(crate) fn is_kv_tensor(name: &str) -> bool {
    name.ends_with("_kcache") || name.ends_with("_vcache") || name.ends_with("_vscale")
}

fn is_gdn_state_tensor(name: &str) -> bool {
    name.ends_with("_S_in")
        || name.ends_with("_S_out")
        || name.ends_with("_cs_in")
        || name.ends_with("_cs_out")
}

pub(crate) fn is_weight_or_table(name: &str) -> bool {
    if matches!(
        name,
        "embed_table"
            | "W_lm"
            | "w_final"
            | "norm_ones"
            | "rope_c"
            | "rope_s"
            | "zero_slot"
            | crate::engine::moe::GATE_CTL
    ) || crate::engine::lm_head::is_fp8_tensor(name)
    {
        return true;
    }
    if let Some(rest) = name.strip_prefix('L') {
        if let Some(sep) = rest.find('_') {
            if rest[..sep].chars().all(|c| c.is_ascii_digit()) && !rest[..sep].is_empty() {
                // [moe/fp8 hook] router, shared gate, FP8 weight scales and site cast scales
                if crate::engine::moe::is_ext_layer_weight(&rest[sep + 1..]) {
                    return true;
                }
                return matches!(
                    &rest[sep + 1..],
                    "w_in"
                        | "w_post"
                        | "W_qg"
                        | "W_k"
                        | "W_v"
                        | "qn_w"
                        | "kn_w"
                        | "W_qkvz"
                        | "W_ba"
                        | "conv_w"
                        | "conv_b"
                        | "A_log"
                        | "dt_bias"
                        | "norm_w"
                        | "W_o"
                        | "W_gate"
                        | "W_up"
                        | "W_down"
                );
            }
        }
    }
    false
}

pub(crate) fn is_generic_layer_weight(name: &str) -> bool {
    // [moe/fp8 hook] the generic per-layer names of the extra layer weights
    if name
        .strip_prefix("L_")
        .is_some_and(crate::engine::moe::is_ext_layer_weight)
    {
        return true;
    }
    matches!(
        name,
        "L_w_in"
            | "L_w_post"
            | "L_W_qg"
            | "L_W_k"
            | "L_W_v"
            | "L_qn_w"
            | "L_kn_w"
            | "L_W_qkvz"
            | "L_W_ba"
            | "L_conv_w"
            | "L_conv_b"
            | "L_A_log"
            | "L_dt_bias"
            | "L_norm_w"
            | "L_W_o"
            | "L_W_gate"
            | "L_W_up"
            | "L_W_down"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The key set is every `(width, chunks)` a prefill runs, for every prompt length up to the
    /// context, from row 0 or from any tile boundary a prefix reuse resumes at, padded or not.
    #[test]
    fn q3_tile_keys_are_every_tile_a_prompt_runs() {
        for (max_ctx, tile) in [(KV_CHUNK, 512u64), (3 * KV_CHUNK, 256), (2 * KV_CHUNK, 448)] {
            let max_chunks = max_ctx / KV_CHUNK;
            for pads in [true, false] {
                let keys = q3_tile_keys(max_ctx, tile, max_chunks, pads);
                let mut run = std::collections::BTreeSet::new();
                for len in 1..=max_ctx {
                    for resume in (0..len).step_by(tile as usize).step_by(3) {
                        let mut pos = resume;
                        while pos < len {
                            let (rows, t, nch) = q3_tile_at(pos, len - pos, tile, max_ctx, max_chunks, pads);
                            assert!(keys.contains(&(t, nch)), "len {len} from {resume}: {t} {nch}");
                            assert!(rows <= t && pos + t <= max_ctx);
                            assert!(pads || rows == t);
                            run.insert((t, nch));
                            pos += rows;
                        }
                    }
                }
                assert_eq!(keys, run);
            }
        }
    }

    /// After `--build-cache` (the load's plan-only pass), a prompt of any length launches only
    /// prefill recipes the pass compiled: every tile of every prompt of up to a few tiles and of
    /// every prompt that ends near the context's end, on contexts that are and are not a whole
    /// number of tiles. Each tile ends inside the context and takes the prompt's rows; the
    /// narrower widths are a handful (not one per row count), and only padding makes that so.
    #[test]
    fn a_padded_prefill_launches_only_recipes_the_build_cache_prepared() {
        use std::collections::BTreeSet;
        for (max_ctx, tile) in [(KV_CHUNK, 512u64), (3 * KV_CHUNK, 256), (2 * KV_CHUNK, 448), (KV_CHUNK, 64)] {
            let max_chunks = max_ctx / KV_CHUNK;
            let keys = q3_tile_keys(max_ctx, tile, max_chunks, true);
            let tails = q3_tail_widths(&keys, tile, true);
            // `settle`: the full tile at every chunk count; the load: each tail at chunk 1; the
            // plan-only pass: the tails' later chunk counts; the routed experts at each width
            let mut attn: BTreeSet<(u64, u64)> =
                crate::core::chunks::recipe_chunk_counts(max_chunks).into_iter().map(|c| (tile, c)).collect();
            attn.extend(tails.iter().map(|&t| (t, 1)));
            attn.extend(q3_later_attn_keys(&keys, tile, max_chunks, true, &tails));
            let widths: BTreeSet<u64> = keys.iter().map(|k| k.0).collect();
            let mut routed: BTreeSet<u64> = widths
                .iter()
                .map(|&w| crate::engine::moe::routed_prefill_rows(w, tile))
                .collect();
            routed.insert(crate::engine::moe::routed_prefill_rows(tile, tile));
            let lens = (1..=3 * tile + 9).chain(max_ctx - 2 * tile..=max_ctx);
            for len in lens {
                let mut pos = 0u64;
                while pos < len {
                    let (rows, t, nch) = q3_tile_at(pos, len - pos, tile, max_ctx, max_chunks, true);
                    assert!(rows >= 1 && rows <= t && pos + t <= max_ctx, "len {len} at {pos}: {rows} of {t}");
                    assert!(attn.contains(&(t, nch)), "len {len} at {pos}: attention T={t} C={nch}");
                    assert!(t == tile || tails.contains(&t), "len {len} at {pos}: embed / DeltaNet T={t}");
                    assert!(
                        routed.contains(&crate::engine::moe::routed_prefill_rows(t.max(rows), tile)),
                        "len {len}: routed experts of T={t}"
                    );
                    pos += rows;
                }
                assert_eq!(pos, len);
            }
            assert!(tails.len() as u64 <= 64 - tile.leading_zeros() as u64 + 2, "{tails:?}");
            // unpadded, the load would take every row count and leave the middle chunk counts
            assert_eq!(q3_tail_widths(&q3_tile_keys(max_ctx, tile, max_chunks, false), tile, false).len() as u64, tile - 1);
        }
    }

    /// Padding stays off where a padded row would reach a statistic: a calibration load. Both
    /// DeltaNet forms stop at the tile's valid rows (see the prefill graph tests).
    #[test]
    fn padding_is_off_for_calibration_only() {
        assert!(q3_tile_pads(false));
        assert!(!q3_tile_pads(true));
        // the `pf_rows` pair sits inside the cursor buffers of the tile loop and of a super-tile
        assert!(PF_ROWS_OFF >= 8 && PF_ROWS_OFF + 8 <= 256);
        let mut b = [0xffu8; 8];
        stage_pf_rows(&mut b, 300).unwrap();
        assert_eq!(b, [0, 0, 0, 0, 44, 1, 0, 0]);
        assert!(stage_pf_rows(&mut b, 1 << 40).is_err());
    }

    #[test]
    fn forced_replay_bypasses_the_recipe_verifier_even_with_a_logprob_readout() {
        let mut p = Qwen3GenParams::default();
        p.logprobs = Some(crate::logprobs::LogprobTap::new(0));
        assert!(p.recipe_drafter(true));
        assert!(!p.recipe_drafter(false));
        p.force_tokens = Some(vec![4, 2]);
        assert!(!p.recipe_drafter(true));
        p.force_tokens = None;
        p.non_speculative = true;
        assert!(!p.recipe_drafter(true));
    }

    fn qwen3_8b_spec() -> ModelSpec {
        let cfg = r#"{
          "model_type": "qwen3",
          "hidden_size": 4096,
          "intermediate_size": 12288,
          "num_hidden_layers": 36,
          "num_attention_heads": 32,
          "num_key_value_heads": 8,
          "head_dim": 128,
          "vocab_size": 151936,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000.0,
          "tie_word_embeddings": false
        }"#;
        ModelSpec::from_config_json(cfg).unwrap()
    }

    fn qwen38_27b_spec() -> ModelSpec {
        let cfg = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
          }
        }"#;
        ModelSpec::from_config_json(cfg).unwrap()
    }

    #[test]
    fn qwen3_8b_graphs_build_and_fingerprint_deterministically() {
        let spec = qwen3_8b_spec();
        spec.validate().unwrap();
        let elfs = vec![("GAUDIUM_A128PREP_G8Q4_ELF".into(), "deadbeef".into())];

        let emb = build_embed_graph(&spec, 16);
        let head = build_head_t1_graph(&spec);
        let pf = build_prefill_attn_layer_graph(&spec, 16, 4096, 1, &elfs);
        let step1 = build_decode_step_graph(&spec, 4096, 1, &elfs);
        let step2 = build_decode_step_graph(&spec, 4096, 1, &elfs);

        assert_eq!(step1.fingerprint("1.24.2"), step2.fingerprint("1.24.2"));
        assert_ne!(pf.fingerprint("1.24.2"), step1.fingerprint("1.24.2"));
        assert_eq!(emb.persistent_tensor_specs().len(), 3);
        assert!(head
            .persistent_tensor_specs()
            .iter()
            .any(|t| t.0 == "tokens"));

        let kv_count = step1
            .persistent_tensor_specs()
            .iter()
            .filter(|t| is_kv_tensor(&t.0))
            .count();
        assert_eq!(kv_count, 72); // 36 layers * (kcache + vcache)
    }

    #[test]
    fn qwen38_27b_hybrid_graphs_cover_48_gdn_and_16_attn_layers() {
        let spec = qwen38_27b_spec();
        spec.validate().unwrap();
        assert_eq!(spec.n_full_attention_layers(), 16);
        assert_eq!(spec.n_linear_layers(), 48);

        let elfs = vec![("GAUDIUM_GDNS_ELF".into(), "cafebabe".into())];
        let pf_lin = build_prefill_linear_layer_graph(&spec, 32, &elfs);
        assert!(pf_lin
            .persistent_tensor_specs()
            .iter()
            .any(|t| t.0 == "L_S_in"));
        assert!(pf_lin
            .persistent_tensor_specs()
            .iter()
            .any(|t| t.0 == "L_S_out"));

        let step = build_decode_step_graph(&spec, 4096, 1, &elfs);
        let specs = step.persistent_tensor_specs();
        let kv_count = specs.iter().filter(|t| is_kv_tensor(&t.0)).count();
        let gdn_s_in = specs.iter().filter(|t| t.0.ends_with("_S_in")).count();
        let gdn_cs_in = specs.iter().filter(|t| t.0.ends_with("_cs_in")).count();
        assert_eq!(kv_count, 32); // 16 full-attention layers * 2
        assert_eq!(gdn_s_in, 48); // 48 linear-attention layers
        assert_eq!(gdn_cs_in, 48);
    }

    #[test]
    fn fp8_fused_kernel_eligibility_pins_current_shapes() {
        use crate::verified::Fp8AddNormPlan;

        let mut gb_fp8 = GraphBuilder::new("test_fp8");
        gb_fp8.set_fp8_weights(true);
        let gb_bf16 = GraphBuilder::new("test_bf16");

        let spec27 = qwen38_27b_spec();
        let spec8 = qwen3_8b_spec();

        // Fused add-norm + FP8 cast plan: 2-output vs 3-output vs unfused.
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec27, true, true, false),
            Fp8AddNormPlan::Fp8AnormOnly {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec27, true, true, true),
            Fp8AddNormPlan::Fp8AnormBoth {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec27, true, false, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec27, false, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_bf16, &spec27, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec8, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {} // norm_plus1 == false
        );

        let mut unaligned = spec27.clone();
        unaligned.hidden = 5120 + 64;
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &unaligned, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );

        let mut too_wide = spec27.clone();
        too_wide.hidden = 6400;
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &too_wide, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );

        let mut moe = spec27.clone();
        moe.n_experts = 128;
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &moe, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );

        // Fused GDN post + FP8 cast: accepts 27B dense Qwen3.5 FP8 on L<l>_, rejects M_/mismatch/BF16.
        assert!(can_fuse_gdn_post_fp8(&gb_fp8, &spec27, "L0_", "L0_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &spec27, "S0_L0_", "L0_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &spec27, "M_", "M_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_bf16, &spec27, "L0_", "L0_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &spec8, "L0_", "L0_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &moe, "L0_", "L0_"));

        let mut bad_gdn_v = spec27.clone();
        bad_gdn_v.gdn_v_heads = 32;
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &bad_gdn_v, "L0_", "L0_"));

        let mut bad_gdn_kdim = spec27.clone();
        bad_gdn_kdim.gdn_k_dim = 64;
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &bad_gdn_kdim, "L0_", "L0_"));

        let mut odd_gdn_v = spec27.clone();
        odd_gdn_v.gdn_v_heads = 47;
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &odd_gdn_v, "L0_", "L0_"));

        // Fused attention post + FP8 cast: accepts 27B single-slot L<l>_ FP8, rejects M_/multi-slot/BF16.
        assert!(can_fuse_attn_post_fp8(&gb_fp8, &spec27, 1, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec27, 1, "M_", "M_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec27, 2, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec27, 0, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec27, 1, "S0_L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_bf16, &spec27, 1, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec8, 1, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &moe, 1, "L3_", "L3_"));
    }

    #[test]
    fn mem_report_covers_prefill_arena_wavefront_vision_prefix_and_vshadow() {
        let mut spec = qwen38_27b_spec();
        spec.n_layers = 4; // 3 GDN + 1 full-attention layer
        spec.fp8_weights = true;
        let vis_cfg = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "image_token_id": 248056,
          "video_token_id": 248057,
          "vision_start_token_id": 248053,
          "vision_end_token_id": 248054,
          "text_config": {
            "rope_parameters": {
              "mrope_interleaved": true,
              "mrope_section": [11, 11, 10],
              "partial_rotary_factor": 0.25,
              "rope_theta": 10000000
            }
          },
          "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 2,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152,
            "in_channels": 3,
            "intermediate_size": 4304,
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 5120,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2
          }
        }"#;
        let vs = crate::vision::VisionSpec::from_json(vis_cfg, None).unwrap();
        let tower =
            crate::vision::vit::VisionTower::plan(vs.clone(), spec.hidden, 1024, 2048, &[1024])
                .unwrap();
        let host_tower = crate::vision::vit::VisionTower::plan_with_device(
            vs,
            spec.hidden,
            8192,
            16_384,
            &[],
            crate::verified::VisDevice::VisHost,
            0,
        )
        .unwrap();

        let (plain_r, plain_total) = hbm_plan_report(&spec, 4096, 64).unwrap();
        assert_eq!(plain_r.total_bytes(), plain_total);
        assert!(plain_r.unclassified().is_empty(), "{:?}", plain_r.unclassified());
        assert!(plain_r.part_bytes("arena") > 0);
        assert!(plain_r.part_bytes("prefill") > 0);

        let (host_r, host_total) =
            hbm_plan_report_with(&spec, 4096, 64, Some(&host_tower), 0, 0, 1).unwrap();
        assert_eq!(host_total, plain_total);
        assert_eq!(host_r.part_bytes("vision"), 0);
        assert!(host_r.matches_plan(host_total));

        let (text_lanes_r, text_lanes_total) =
            hbm_plan_report_with(&spec, 4096, 64, None, 0, 0, 4).unwrap();
        assert!(text_lanes_r.matches_plan(text_lanes_total));
        let (host_lanes_r, host_lanes_total) =
            hbm_plan_report_with(&spec, 4096, 64, Some(&host_tower), 0, 0, 4).unwrap();
        assert_eq!(host_lanes_r.part_bytes("vision"), 0);
        assert!(host_lanes_r.part_bytes("lanes") > text_lanes_r.part_bytes("lanes"));
        assert!(host_lanes_r.matches_plan(host_lanes_total));
        let expected_rope_delta = 3 * 2 * crate::verified::ln_lane_buf_bytes(128 * 4096 * 4);
        assert_eq!(
            host_lanes_r.part_bytes("lanes") - text_lanes_r.part_bytes("lanes"),
            expected_rope_delta
        );

        let (full_r, full_total) =
            hbm_plan_report_with(&spec, 4096, 64, Some(&tower), 2, 96u64 << 30, 1).unwrap();
        assert_eq!(full_r.total_bytes(), full_total);
        assert!(full_r.unclassified().is_empty(), "{:?}", full_r.unclassified());
        assert!(full_r.part_bytes("arena") > 0);
        assert!(full_r.part_bytes("vision") > 0);
        assert!(full_r.part_bytes("prefix") > 0);
        // Retained prepared V (`L_vnat8` in the FP8 s16=2 path) expands the `prefill` part when HBM has room.
        assert!(
            full_r.part_bytes("prefill") > plain_r.part_bytes("prefill"),
            "expected retained V to increase prefill bytes ({} vs {})",
            full_r.part_bytes("prefill"),
            plain_r.part_bytes("prefill")
        );
    }

    #[test]
    fn per_lane_rope_and_extra_rope_fit_estimate() {
        assert!(!use_per_lane_rope(1, true, true));
        assert!(use_per_lane_rope(2, true, true));
        assert!(use_per_lane_rope(3, true, true));
        assert!(use_per_lane_rope(4, true, true));
        assert!(crate::verified::ln_use_per_lane_rope(8, 2, true, true));
        assert!(!crate::verified::ln_use_per_lane_rope(2, 3, true, true));
        assert!(crate::verified::ln_use_per_lane_rope(3, 3, true, true));
        assert!(crate::verified::ln_use_per_lane_rope(4, 3, true, true));
        assert!(!use_per_lane_rope(4, false, true));
        assert!(!use_per_lane_rope(4, true, false));
        assert!(!crate::verified::ln_vision_shares_rope(false, false));
        assert!(!crate::verified::ln_vision_shares_rope(false, true));
        assert!(crate::verified::ln_vision_shares_rope(true, false));
        assert!(!crate::verified::ln_vision_shares_rope(true, true));

        // 1 lane fits without extra RoPE (`shared_1 + lane_bytes <= usable`), while 2 lanes need
        // `extra_per_lane` as well (`shared_1 + 2 * lane_bytes + extra_per_lane > usable`).
        let lane_bytes = 1000;
        let extra_per_lane = 512;
        let shared_1 = 5000;
        let usable = 7200;
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(
                lane_bytes,
                extra_per_lane,
                shared_1,
                usable,
                PER_LANE_ROPE_MIN_LANES,
                true,
                true,
            ),
            1
        );
        // Naive shared-inclusive fit understates 0 when charging `extra_per_lane` inside `shared`.
        let shared_2 = shared_1 + extra_per_lane;
        assert!(shared_2 + 2 * lane_bytes > usable);
        assert_eq!(
            crate::core::lanes::lanes_fit(lane_bytes, shared_2, 6100),
            0
        );
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(
                lane_bytes,
                extra_per_lane,
                shared_1,
                6100,
                PER_LANE_ROPE_MIN_LANES,
                true,
                true,
            ),
            1
        );
        // Threshold transition at `min_lanes = 3`:
        // 2 lanes cost 100 + 2*20 = 140 (no extra RoPE below threshold);
        // 3 lanes cost 100 + 3*20 + 2*10 = 180 (extra RoPE applies from lane 1 onward).
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(20, 10, 100, 140, 3, true, true),
            2
        );
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(20, 10, 100, 179, 3, true, true),
            2
        );
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(20, 10, 100, 180, 3, true, true),
            3
        );
        // Without vision or decoder RoPE, all 3 lanes fit at 160 without extra RoPE charges.
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(20, 10, 100, 160, 3, false, true),
            3
        );
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(20, 10, 100, 160, 3, true, false),
            3
        );
    }
}
