//! Intel Gaudi 2 execution engine for the Gemma 4 text decoders (E2B, E4B, 12B, 31B): BF16 or
//! FP8 projection / MLP weights (`gemma4_fp8`), non-speculative decode, and speculative decode
//! with the size's own drafter checkpoint or a published block drafter (child module
//! `gemma4_spec`).
//!
//! What the family needs from the chip, and how this engine lays it out:
//!
//! - **Two layer kinds, two kinds of state.** A *global* (`full_attention`) layer is causal over
//!   the whole context: its K / V live in chunk-major caches of `Lmax` rows that every decode step
//!   reads through the MME (`batch_gemm`), one bucket of 4096-row chunks at a time. A *sliding*
//!   layer sees the last `W` positions only, so its K / V live in a **ring** of `RING` slots
//!   (`slot = position mod RING`, `RING` the power of two at or above `W + rows_of_a_pass - 1`):
//!   bounded HBM and a bounded number of key rows read per step, whatever the context length.
//!   The ring softmax masks by ring distance, so rows of a pass that lie ahead of a row and stale
//!   rows of an earlier request are never attended.
//! - **Layers without keys of their own** (the small sizes' `num_kv_shared_layers`): such a layer
//!   projects queries only and attends the ring / cache of the last layer of its kind that has
//!   keys, which already ran the same rows earlier in the pass. No K / V state at all for them.
//! - **Per-layer input embeddings** (the small sizes): one gather of a `{layers x 256}`-wide table
//!   row per token plus one GEMM of the input embedding gives every layer's 256-value input.
//!   A prefill tile computes them once into a layer-major buffer that each layer's recipe reads
//!   its block of; a decode step splits them inside its one recipe.
//! - **Readout**: tied embedding table as the lm_head (one copy in HBM), the logit soft cap on the
//!   card, and the family's own arg-max (lowest id among equal maxima, any sign) because the cap
//!   merges neighbouring BF16 logits into exact ties.
//!
//! Execution follows the engine pattern of this crate: every graph goes through `GraphBuilder`
//! (full fingerprint coverage, recipe cache), device memory is summed up front, allocated exactly
//! and sealed, prefill runs generic single-layer recipes bound per layer at launch, and decode is
//! one monolithic `synLaunch` per token with a pre-validated binding list.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::core::budget::SequenceBudget;
use crate::core::gemma4::Gemma4Rope;
use crate::engine::fp8_graph::{
    add_linear_fp8, add_linear_fp8_interm, is_fp8_aux_suffix, is_fp8_matrix, ActCalibrator,
};
use crate::engine::gemma4_fp8::G4Fp8Packer;
use crate::engine::gemma4_packer::Gemma4Packer;
use crate::engine::{EngineConfig, GenParams, GenReport};
use crate::json::{parse_json, JsonValue};
use crate::kernels::KernelEnv;
use crate::live_report::LiveReporter;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::safetensors::SafetensorsStore;
use crate::sampler::{sample_row, SampleParams};
use crate::synapse::device::{HbmArena, HpuDevice, PinnedBuf};
use crate::synapse::ffi::{SynDataType, SynapseApi};
use crate::synapse::graph::{CompiledRecipe, GraphBuilder, PreparedLaunch, TensorId};
use crate::synapse::ops::{as_param_bytes, u32_params, TransposeParams};
use crate::synapse::recipe_cache::RecipeCache;
use crate::verified::{align_up, g4v_arena_step, g4v_part_bytes, g4v_take_bytes, HbmCat};

use crate::engine::graph_shared::{self, mib};
pub(crate) use crate::engine::graph_shared::select_exact_bindings;
pub use crate::engine::graph_shared::{greedy_step_ahead_allowed, step_ahead_allowed_for, step_bucket};

#[path = "gemma4_spec.rs"]
pub mod spec;
// The family on Direct-SCAL: layout, programs and runtime without Synapse graphs.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod direct;
// Image input: the image path (a tower or the unified embedder), its preprocessing, and the
// hand-over of the soft tokens to the prefill.
#[path = "gemma4_vision.rs"]
pub mod vision;
// Parallel lanes (`--parallel N`) for batched K=0, Assistant, and DFlash decode.
#[path = "gemma4_lanes.rs"]
pub mod lanes_rt;
// Audio input: the E sizes' encoder geometry, the host inputs of a clip, the request's
// admission and where a clip's soft tokens land.
#[path = "gemma4_audio.rs"]
pub mod audio;
// The prefill of a prompt with images: the embedding stage of image rows and the two-way image
// blocks of the sliding layers.
#[path = "gemma4_units.rs"]
mod units;
// The prefill recipes a request launches (picked here for the prefill and for `--build-cache`),
// and `--build-cache`.
#[path = "gemma4_recipes.rs"]
pub(super) mod recipes;
// Activation steering (`--steer`): the projection after one layer, its dose cell, the prompt
// boundary's verdict.
#[path = "gemma4_steer.rs"]
pub(super) mod steer_rt;

/// One image or audio clip of a request, in prompt order.
pub(crate) enum MediaItem {
    Image(crate::vision::PreparedImage),
    Audio(crate::audio::ClipFeatures),
}

pub(crate) enum G4PrefillOut {
    Cancelled {
        ttft_ms: f64,
    },
    Done {
        first_tok: i32,
        h_addr: u64,
        ttft_ms: f64,
        prefill_tok_s: f64,
    },
}

/// A prompt's prefill between two tiles (lanes run it slice by slice): the rows done and what
/// the readout after the last tile needs.
pub(super) struct G4Prefill {
    pos: usize,
    last_tile: u64,
    /// The prompt rows that tile took (a padded last tile is wider: `units::text_tile_at`).
    last_rows: u64,
    /// The media path's output rows (it runs the whole prompt).
    last_out: Option<u64>,
    recipe_ms: f64,
    t_prefill: Instant,
    /// The engine's prefill tile, in rows.
    tile: u64,
}

impl G4Prefill {
    /// Tiles left of a prompt of `prompt_len` rows.
    pub(super) fn tiles_left(&self, prompt_len: usize) -> u64 {
        g4_tiles_left(prompt_len as u64, self.pos as u64, self.tile)
    }
}

/// Tiles of `tile` rows left of a prompt of `prompt_len` rows of which `done` are in.
// TODO(rusty-bends-overhaul): zero exactly when every prompt row is in; a steering restart
// (rows done back to 0) raises it back to the whole prompt's count.
pub(super) fn g4_tiles_left(prompt_len: u64, done: u64, tile: u64) -> u64 {
    if tile == 0 {
        return 0;
    }
    prompt_len.saturating_sub(done).div_ceil(tile)
}

/// Rows of one chunk of a global layer's K / V cache (the chunked softmax kernel's `C`).
pub const G4_CHUNK: u64 = 4096;
/// Largest prefill tile planned into the activation scratch.
pub const G4_MAX_PREFILL_TILE: u64 = 256;
/// Smallest prefill tile the memory planner falls back to before refusing a configuration.
const G4_MIN_PREFILL_TILE: u64 = 16;
// --- readout: the decode step's byte model (host-only) ---
#[path = "gemma4_readout.rs"]
mod readout;
// step taps: what the features on the NIC cores and the capture read of a decode step
#[path = "gemma4_insight.rs"]
mod ins_rt;

/// The step-tap description of a model this engine serves (`engine::insight::TapModel`): what
/// the features on the NIC cores and the capture read of its decode steps.
pub fn tap_model(spec: &ModelSpec) -> Result<crate::engine::insight::TapModel, String> {
    Ok(ins_rt::tap_model(&G4Dims::from_spec(spec, 1, G4NormMode::Row)?))
}

/// Largest ring the ring softmax kernel stages.
const G4_MAX_RING: u64 = 4096;
/// Shared recipe workspace floor, so lazily compiled recipes never need a device allocation.
const MIN_SHARED_WORKSPACE_BYTES: u64 = 256 * 1024 * 1024;
/// Reusable pinned host staging buffer for chunked weight uploads and state zeroing.
const STAGE_BUF_BYTES: usize = 64 * 1024 * 1024;
use crate::core::hbm::HBM_HEADROOM_BYTES;
const RMS_EPS: f32 = 1e-6;

/// Kernel ELFs every Gemma 4 graph may be handed by the graph-compiler glue.
const GEMMA4_ELFS: &[&str] = &[
    "GAUDIUM_GAPREP_ELF",
    "GAUDIUM_GAPREPK_ELF",
    "GAUDIUM_GAQPREP_ELF",
    "GAUDIUM_GASOFTR_ELF",
    "GAUDIUM_ASOFTC_ELF",
    "GAUDIUM_GACOMB4_ELF",
    "GAUDIUM_GACOMB8_ELF",
    "GAUDIUM_GAPOST_ELF",
    "GAUDIUM_GAGELU_ELF",
    "GAUDIUM_GASOFTCAP_ELF",
    "GAUDIUM_GAARGMAX_ELF",
    "GAUDIUM_GARMSNORM_ELF",
];

/// Which RMS-norm node the layer graphs use.
///
/// The vendor norm's `1 / rms` of a row can move by an f32 step with the number of rows in the
/// pass; the family's own row norm (`gaudium_ga_rmsnorm`) gives a row the same bits in any pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum G4NormMode {
    /// Vendor norm node everywhere.
    Vendor,
    /// Row norm in prefill tile recipes, vendor node in the decode step.
    Tile,
    /// Row norm everywhere.
    Row,
}

impl G4NormMode {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "vendor" => Ok(Self::Vendor),
            "tile" => Ok(Self::Tile),
            "row" => Ok(Self::Row),
            other => Err(format!(
                "GAUDIUM_G4_NORM={other}: expected row, tile or vendor"
            )),
        }
    }

    fn row_norm(self, tile_recipe: bool) -> bool {
        match self {
            Self::Vendor => false,
            Self::Tile => tile_recipe,
            Self::Row => true,
        }
    }

    fn is_batch_invariant(self) -> bool {
        matches!(self, Self::Row)
    }

    fn is_fp8_safe(self) -> bool {
        matches!(self, Self::Row)
    }
}

/// The four layer shapes a Gemma 4 decoder can hold; one generic prefill recipe per shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum G4LayerKind {
    Sliding,
    SlidingShared,
    Global,
    GlobalShared,
}

impl G4LayerKind {
    pub fn is_global(self) -> bool {
        matches!(self, Self::Global | Self::GlobalShared)
    }

    pub fn is_shared(self) -> bool {
        matches!(self, Self::SlidingShared | Self::GlobalShared)
    }

    fn tag(self) -> &'static str {
        match self {
            Self::Sliding => "s",
            Self::SlidingShared => "ss",
            Self::Global => "g",
            Self::GlobalShared => "gs",
        }
    }
}

/// Everything the graphs and the packer derive from `config.json`, validated once.
#[derive(Debug, Clone)]
pub struct G4Dims {
    pub hid: u64,
    pub inter: u64,
    /// MLP width of a layer without keys of its own (`use_double_wide_mlp`: twice `inter`).
    pub inter_shared: u64,
    pub vocab: u64,
    pub n_layers: usize,
    pub nh: u64,
    pub s_nkv: u64,
    pub s_dh: u64,
    pub g_nkv: u64,
    pub g_dh: u64,
    pub window: u64,
    pub ring: u64,
    /// Global layers have no `v_proj`: V is the unweighted norm of the `k_proj` rows.
    pub keqv: bool,
    pub softcap: f32,
    /// Per-layer input width (0: the model has none).
    pub ple: u64,
    /// First layer without keys of its own (`n_layers` when every layer has keys).
    pub first_shared: usize,
    pub src_s: Option<usize>,
    pub src_g: Option<usize>,
    pub s_pairs: u64,
    pub g_pairs: u64,
    pub s_theta: f64,
    pub g_theta: f64,
    pub norm: G4NormMode,
    /// Projection and MLP matrices run as per-output-channel FP8 GEMMs (`engine/fp8_graph.rs`).
    pub fp8: bool,
    /// Step taps (`engine/insight/`): the tensors of the batched lane steps that a feature reads
    /// (`L<l>_out`, `L<l>_qb`; empty without one). The batched trunk exposes them
    /// (`GraphBuilder::expose`): device memory of their own instead of the workspace (each
    /// slot's own `s<j>_L<l>_qb`).
    pub tap_keep: Vec<String>,
    /// Activation steering (`--steer`, `engine/gemma4_steer.rs`): the layer whose output rows
    /// the projection rewrites (`None`: the graphs are those of a load without it).
    pub steer: Option<steer_rt::G4SteerAt>,
    global: Vec<bool>,
}

impl G4Dims {
    /// Derives and checks the family's dims. `max_pass_rows` is the widest pass (prefill tile)
    /// a sliding layer's ring must hold beside its window.
    pub fn from_spec(
        spec: &ModelSpec,
        max_pass_rows: u64,
        norm: G4NormMode,
    ) -> Result<Self, String> {
        if spec.family != ModelFamily::Gemma4 {
            return Err(format!("not a Gemma 4 model: family {:?}", spec.family));
        }
        let g4 = spec
            .gemma4
            .as_ref()
            .ok_or("Gemma 4 model without its gemma4 spec block")?;
        let n_layers = spec.n_layers as usize;
        if n_layers == 0 || spec.layer_types.len() != n_layers {
            return Err(format!(
                "layer_types has {} entries for num_hidden_layers={n_layers}",
                spec.layer_types.len()
            ));
        }
        let mut global = Vec::with_capacity(n_layers);
        for (l, t) in spec.layer_types.iter().enumerate() {
            match t.as_str() {
                "full_attention" => global.push(true),
                "sliding_attention" => global.push(false),
                other => {
                    return Err(format!(
                        "layer_types[{l}] = \"{other}\": a Gemma 4 layer is sliding_attention or full_attention"
                    ))
                }
            }
        }
        if !spec.tie_word_embeddings {
            return Err("tie_word_embeddings=false: the readout reads the embedding table".into());
        }
        if spec.fp8_quantized {
            return Err("quantization_config present: this engine runs BF16 checkpoints".into());
        }
        if !spec.hidden.is_multiple_of(128) || !spec.vocab.is_multiple_of(256) {
            return Err(format!(
                "hidden_size {} must be a multiple of 128 and vocab_size {} of 256",
                spec.hidden, spec.vocab
            ));
        }
        if (spec.rms_eps - 1e-6).abs() > 1e-12 {
            return Err(format!(
                "rms_norm_eps {}: the attention front-end kernel has eps 1e-6 as a literal",
                spec.rms_eps
            ));
        }
        if !(g4.s_rope_type.is_empty() || g4.s_rope_type == "default")
            || (g4.s_partial - 1.0).abs() > 1e-12
        {
            return Err(format!(
                "sliding rope_type \"{}\" / partial factor {}: the sliding tables rotate every pair",
                g4.s_rope_type, g4.s_partial
            ));
        }
        if !(2..=G4_MAX_RING).contains(&g4.sliding_window) {
            return Err(format!(
                "sliding_window {}: 2..{G4_MAX_RING}",
                g4.sliding_window
            ));
        }
        if g4.softcap < 0.0 || (g4.softcap > 0.0 && g4.softcap < 1.0) {
            return Err(format!("final_logit_softcapping {}", g4.softcap));
        }
        if g4.ple_dim % 128 != 0 || g4.ple_dim > 1024 {
            return Err(format!(
                "hidden_size_per_layer_input {}: a multiple of 128, at most 1024",
                g4.ple_dim
            ));
        }
        if g4.ple_dim > 0 && g4.ple_vocab != spec.vocab {
            return Err(format!(
                "vocab_size_per_layer_input {} differs from vocab_size {}",
                g4.ple_vocab, spec.vocab
            ));
        }
        if g4.kv_shared as usize >= n_layers {
            return Err(format!(
                "num_kv_shared_layers {} of {n_layers} layers: at least one layer needs keys",
                g4.kv_shared
            ));
        }
        let first_shared = n_layers - g4.kv_shared as usize;
        let (mut src_s, mut src_g) = (None, None);
        for (l, &is_g) in global.iter().enumerate().take(first_shared) {
            if is_g {
                src_g = Some(l);
            } else {
                src_s = Some(l);
            }
        }
        if !global.iter().take(first_shared).any(|&g| g) {
            return Err("no full_attention layer with keys of its own".into());
        }
        for l in 0..n_layers {
            let donor = if l < first_shared {
                0
            } else {
                let d_opt = if global[l] { src_g } else { src_s };
                d_opt.ok_or_else(|| {
                    format!(
                        "layer {l} has no keys of its own and no layer of its kind below layer {first_shared} to read them from"
                    )
                })?
            };
            let src = crate::verified::g4l_kv_source(l as u64, first_shared as u64, donor as u64)
                as usize;
            let same_kind = src < n_layers && global[l] == global[src];
            if !crate::verified::g4l_kv_source_valid(
                l as u64,
                first_shared as u64,
                src as u64,
                same_kind,
            ) {
                return Err(format!(
                    "layer {l} has invalid KV source {src} (first_shared={first_shared})"
                ));
            }
        }

        let need = g4.sliding_window + max_pass_rows.max(1) - 1;
        let mut ring = 256u64;
        while ring < need {
            ring *= 2;
        }
        if !crate::verified::g4l_ring_ok(
            ring,
            g4.sliding_window,
            max_pass_rows.max(1),
            false,
            G4_MAX_RING,
        ) {
            return Err(format!(
                "sliding window {} + a pass of {max_pass_rows} rows needs a ring of {ring} slots (at most {G4_MAX_RING})",
                g4.sliding_window
            ));
        }

        let s_pairs = Gemma4Rope::rotated_pairs(&g4.s_rope_type, g4.s_partial, spec.head_dim);
        let g_pairs = Gemma4Rope::rotated_pairs(&g4.g_rope_type, g4.g_partial, g4.global_head_dim);
        // One table vector pair per 128 rotated pairs; the kernels take at most half a head.
        for (kind, pairs, dh) in [
            ("sliding", s_pairs, spec.head_dim),
            ("global", g_pairs, g4.global_head_dim),
        ] {
            if pairs == 0 || pairs.div_ceil(128) > dh / 256 {
                return Err(format!(
                    "{kind} RoPE: {pairs} rotated pairs for a head of {dh} channels"
                ));
            }
        }

        Ok(Self {
            hid: spec.hidden,
            inter: spec.intermediate,
            inter_shared: spec.intermediate * if g4.double_wide_mlp { 2 } else { 1 },
            vocab: spec.vocab,
            n_layers,
            nh: spec.n_heads,
            s_nkv: spec.n_kv_heads,
            s_dh: spec.head_dim,
            g_nkv: g4.global_kv_heads,
            g_dh: g4.global_head_dim,
            window: g4.sliding_window,
            ring,
            keqv: g4.k_eq_v,
            softcap: g4.softcap as f32,
            ple: g4.ple_dim,
            first_shared,
            src_s,
            src_g,
            s_pairs,
            g_pairs,
            s_theta: g4.s_theta,
            g_theta: g4.g_theta,
            norm,
            fp8: spec.fp8_weights,
            tap_keep: Vec::new(),
            steer: None,
            global,
        })
    }

    pub fn is_global(&self, l: usize) -> bool {
        self.global[l]
    }

    pub fn is_shared(&self, l: usize) -> bool {
        l >= self.first_shared
    }

    pub fn kind(&self, l: usize) -> G4LayerKind {
        match (self.is_global(l), self.is_shared(l)) {
            (false, false) => G4LayerKind::Sliding,
            (false, true) => G4LayerKind::SlidingShared,
            (true, false) => G4LayerKind::Global,
            (true, true) => G4LayerKind::GlobalShared,
        }
    }

    /// MLP width of layer `l`.
    pub fn layer_inter(&self, l: usize) -> u64 {
        if self.is_shared(l) {
            self.inter_shared
        } else {
            self.inter
        }
    }

    /// `(kv heads, head width)` of a layer kind.
    pub fn heads(&self, glob: bool) -> (u64, u64) {
        if glob {
            (self.g_nkv, self.g_dh)
        } else {
            (self.s_nkv, self.s_dh)
        }
    }

    /// The layer whose K / V layer `l` attends (itself unless it has no keys of its own).
    pub fn kv_source(&self, l: usize) -> usize {
        let donor = if self.is_global(l) {
            self.src_g.unwrap_or(0)
        } else {
            self.src_s.unwrap_or(0)
        };
        crate::verified::g4l_kv_source(l as u64, self.first_shared as u64, donor as u64) as usize
    }

    fn rope_width(&self, glob: bool) -> u64 {
        128 * if glob { self.g_pairs } else { self.s_pairs }.div_ceil(128)
    }

    /// Every layer kind present, in a stable order.
    pub fn kinds(&self) -> Vec<G4LayerKind> {
        let mut v: Vec<G4LayerKind> = (0..self.n_layers).map(|l| self.kind(l)).collect();
        v.sort();
        v.dedup();
        v
    }
}

// ============================================================================
// Pure graph builders (host-testable without the card)
// ============================================================================

fn kv_names(glob: bool) -> (&'static str, &'static str) {
    if glob {
        ("kcache", "vcache")
    } else {
        ("kring", "vring")
    }
}

fn rope_names(glob: bool) -> (&'static str, &'static str) {
    if glob {
        ("rope_c", "rope_s")
    } else {
        ("rope_sc", "rope_ss")
    }
}

/// Gemma 4 RMS norm with a plain weight, rounded once: `y = bf16(x * rsqrt(mean(x^2) + eps) * w)`
/// over the `c` channels of each of the `cols` rows.
fn g4_tensor(
    gb: &mut GraphBuilder,
    name: impl Into<String>,
    dt: SynDataType,
    dims: &[u64],
    inter: bool,
) -> TensorId {
    if inter {
        gb.add_intermediate(name, dt, dims)
    } else {
        gb.add_persistent_tensor(name, dt, dims)
    }
}

/// RMS norm over `cols` columns of width `c` (`row`: row norm vs vendor norm).
fn g4_norm(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    y_name: &str,
    c: u64,
    cols: u64,
    row: bool,
) -> TensorId {
    g4_norm_as(gb, x, w_name, y_name, c, cols, row, false)
}

pub(super) fn g4_norm_as(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    y_name: &str,
    c: u64,
    cols: u64,
    row: bool,
    inter: bool,
) -> TensorId {
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[c]);
    let y = g4_tensor(gb, y_name, SynDataType::Bf16, &[c, cols], inter);
    if row {
        gb.add_node(
            "gaudium_ga_rmsnorm",
            format!("{y_name}_norm"),
            &[x, w],
            &[y],
            &RMS_EPS.to_le_bytes(),
        );
    } else {
        let ir = g4_tensor(gb, format!("{y_name}_ir"), SynDataType::Float, &[1, cols], inter);
        gb.op_rms_norm_bf16(format!("{y_name}_norm"), x, w, y, ir, RMS_EPS, false);
    }
    y
}

/// BF16 linear projection `y {n, t} = W {k, n}^T . x {k, t}`.
fn g4_linear(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
) -> TensorId {
    g4_linear_as(gb, x, w_name, k, n, t, y_name, false)
}

pub(super) fn g4_linear_as(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
    inter: bool,
) -> TensorId {
    if gb.fp8_weights() && is_fp8_matrix(w_name) {
        if inter {
            return add_linear_fp8_interm(gb, x, w_name, k, n, t, y_name);
        }
        return add_linear_fp8(gb, x, w_name, k, n, t, y_name);
    }
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[k, n]);
    let y = g4_tensor(gb, y_name, SynDataType::Bf16, &[n, t], inter);
    gb.op_gemm(format!("{y_name}_gemm"), x, w, y, false, true);
    y
}

/// A new graph of this family: kernel fingerprints, and for FP8 weights the FP8 GEMM form with
/// the graph compiler's persistent-output reuse off. (The compiler splits an FP8 GEMM into an MME
/// node writing unscaled sums and a scaling node, and may park those sums in the memory of a
/// persistent output a later node writes; a ring or a cache is written only in part by its
/// kernel, so the rest would keep them.) A graph that writes a cache or ring marks it kept, which
/// turns the reuse off in BF16 too.
fn g4_graph(d: &G4Dims, name: String, elf_hashes: &[(String, String)]) -> GraphBuilder {
    let mut gb = GraphBuilder::new(name);
    record_elfs(&mut gb, elf_hashes);
    gb.set_fp8_weights(d.fp8);
    gb.set_noreuse(d.fp8);
    gb
}

/// A second view of `x` with other dims (no data moves: a workspace tensor behind a reshape).
fn g4_view(
    gb: &mut GraphBuilder,
    x: TensorId,
    name: &str,
    dtype: SynDataType,
    dims: &[u64],
) -> TensorId {
    let v = gb.add_intermediate(name, dtype, dims);
    gb.op_reshape(format!("{name}_rs"), x, v);
    v
}

/// Where one layer's attention state and inputs come from.
struct G4LayerIo<'a> {
    /// Tensor-name prefix of the layer's weights and activations (`"L7_"`, or `"L_"` generic).
    lpfx: &'a str,
    /// Prefix of the K / V tensors it attends (its own, or its key source's).
    kv_pfx: &'a str,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    /// The layer's per-layer input `{ple, t}`.
    pli: Option<TensorId>,
    /// A sliding layer of a tile with image rows: positions after its own that each row also
    /// attends (`ext {t}`, the rest of its image block; the ring softmax with an extension).
    ext: Option<TensorId>,
    /// Only the layer's key / value write (a later tile's keys put into the ring before an
    /// earlier tile's image block attends them): the graph ends after the attention front end.
    kv_only: bool,
}

/// Appends one Gemma 4 decoder layer over `t` rows at positions `cursor + row`:
///
/// ```text
/// h = norm_in(x);  q, k [, v] = W h;  q / K = rope(norm(.) w),  V = norm(v or k)
/// a = softmax(q K^T + mask) V                      (scale 1; f32 scores and sums)
/// x2 = x + norm_pa(W_o a)
/// xs = x2 + norm_pf(W_down (gelu_tanh(W_gate n) * W_up n)),   n = norm_post(x2)
/// [xs = xs + norm_pl(W_pp (gelu_tanh(W_pg xs) * pli))]         per-layer input
/// out = xs * layer_scalar
/// ```
#[allow(clippy::too_many_arguments)]
fn append_g4_layer(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    x: TensorId,
    io: &G4LayerIo<'_>,
    glob: bool,
    shared: bool,
    inter: u64,
    t: u64,
    nch: u64,
    row: bool,
) -> TensorId {
    let l = io.lpfx;
    let hid = d.hid;
    let nh = d.nh;
    let (nkv, dh) = d.heads(glob);
    let gq = nh / nkv;
    let r = gq * t;
    let (c, nch) = if glob { (G4_CHUNK, nch) } else { (d.ring, 1) };
    let b = nkv * nch;
    let keqv = glob && d.keqv;
    let (kk, vk) = kv_names(glob);

    let h = g4_norm(gb, x, &format!("{l}w_in"), &format!("{l}h"), hid, t, row);
    let q = g4_linear(
        gb,
        h,
        &format!("{l}W_qg"),
        hid,
        nh * dh,
        t,
        &format!("{l}qg"),
    );

    let kcache;
    let vcache;
    let qb;
    if shared {
        let qn_w = gb.get_or_add_persistent_tensor(format!("{l}qn_w"), SynDataType::Float, &[dh]);
        qb = gb.add_persistent_tensor(format!("{l}qb"), SynDataType::Bf16, &[dh, r, b]);
        kcache = gb.get_or_add_persistent_tensor(
            format!("{}{kk}", io.kv_pfx),
            SynDataType::Bf16,
            &[dh, c, b],
        );
        vcache = gb.get_or_add_persistent_tensor(
            format!("{}{vk}", io.kv_pfx),
            SynDataType::Bf16,
            &[dh, c, b],
        );
        // node params: coff = 0, same = 0 (row t at position cursor + t)
        gb.add_node(
            "gaudium_ga_qprep",
            format!("{l}attn_qprep"),
            &[q, qn_w, io.rope_c, io.rope_s, io.cursor],
            &[qb],
            &u32_params(&[0, 0]),
        );
    } else {
        let k = g4_linear(
            gb,
            h,
            &format!("{l}W_k"),
            hid,
            nkv * dh,
            t,
            &format!("{l}k"),
        );
        let v = if keqv {
            None
        } else {
            Some(g4_linear(
                gb,
                h,
                &format!("{l}W_v"),
                hid,
                nkv * dh,
                t,
                &format!("{l}v"),
            ))
        };
        let qn_w = gb.get_or_add_persistent_tensor(format!("{l}qn_w"), SynDataType::Float, &[dh]);
        let kn_w = gb.get_or_add_persistent_tensor(format!("{l}kn_w"), SynDataType::Float, &[dh]);
        qb = gb.add_persistent_tensor(format!("{l}qb"), SynDataType::Bf16, &[dh, r, b]);
        kcache = gb.get_or_add_persistent_tensor(
            format!("{}{kk}", io.kv_pfx),
            SynDataType::Bf16,
            &[dh, c, b],
        );
        vcache = gb.get_or_add_persistent_tensor(
            format!("{}{vk}", io.kv_pfx),
            SynDataType::Bf16,
            &[dh, c, b],
        );
        let mut ins = vec![q, k];
        if let Some(v) = v {
            ins.push(v);
        }
        ins.extend_from_slice(&[qn_w, kn_w, io.rope_c, io.rope_s, io.cursor]);
        // node params: coff = 0, ring (1: one chunk of RING slots, slot = position mod RING)
        gb.add_node(
            "gaudium_ga_prep",
            format!("{l}attn_prep"),
            &ins,
            &[qb, kcache, vcache],
            &u32_params(&[0, u32::from(!glob)]),
        );
        // the prep writes some rows of the cache or ring: the compiler must not park a workspace
        // tensor in the rest (persistent-output reuse goes off with a kept tensor)
        gb.mark_kept(kcache);
        gb.mark_kept(vcache);
    }
    if io.kv_only {
        return qb;
    }

    let scores = gb.add_persistent_tensor(format!("{l}scores"), SynDataType::Float, &[c, r, b]);
    gb.op_batch_gemm(format!("{l}qk"), qb, kcache, scores, false, true);
    let pm = gb.add_persistent_tensor(format!("{l}P"), SynDataType::Bf16, &[c, r, b]);
    let stats = gb.add_persistent_tensor(format!("{l}stats"), SynDataType::Float, &[64, 2, r, b]);
    if glob {
        // node params: T, nch, coff, mode 0 (a row sees positions up to its own)
        gb.add_node(
            "gaudium_attn_softmax_chunk",
            format!("{l}softmax"),
            &[scores, io.cursor],
            &[pm, stats],
            &u32_params(&[t as u32, nch as u32, 0, 0]),
        );
    } else if let Some(ext) = io.ext {
        // node params: T, coff, W, mode (not read): row t at its own position, seeing the
        // positions (p - W, p + ext[t]]
        gb.add_node(
            "gaudium_ga_softmax_ringx",
            format!("{l}softmax"),
            &[scores, io.cursor, ext],
            &[pm, stats],
            &u32_params(&[t as u32, 0, d.window as u32, 0]),
        );
    } else {
        // node params: T, coff, W, mode 0 (row t at its own position, masked by ring distance)
        gb.add_node(
            "gaudium_ga_softmax_ring",
            format!("{l}softmax"),
            &[scores, io.cursor],
            &[pm, stats],
            &u32_params(&[t as u32, 0, d.window as u32, 0]),
        );
    }
    let ao_part = gb.add_persistent_tensor(format!("{l}ao_part"), SynDataType::Float, &[dh, r, b]);
    gb.op_batch_gemm(format!("{l}pv"), pm, vcache, ao_part, false, false);
    let ao = gb.add_persistent_tensor(format!("{l}ao"), SynDataType::Float, &[dh, r, nkv]);
    gb.add_node(
        "gaudium_ga_combine",
        format!("{l}combine"),
        &[ao_part, stats],
        &[ao],
        &u32_params(&[nch as u32]),
    );
    let core = gb.add_persistent_tensor(format!("{l}core"), SynDataType::Bf16, &[nh * dh, t]);
    gb.add_node(
        "gaudium_ga_post",
        format!("{l}attn_post"),
        &[ao],
        &[core],
        &[],
    );
    let attn = g4_linear(
        gb,
        core,
        &format!("{l}W_o"),
        nh * dh,
        hid,
        t,
        &format!("{l}attn"),
    );

    let pa = g4_norm(
        gb,
        attn,
        &format!("{l}w_pa"),
        &format!("{l}pa"),
        hid,
        t,
        row,
    );
    let x2 = gb.add_persistent_tensor(format!("{l}x2"), SynDataType::Bf16, &[hid, t]);
    gb.op_add_bf16(format!("{l}x2_add"), x, pa, x2);
    let h2 = g4_norm(
        gb,
        x2,
        &format!("{l}w_post"),
        &format!("{l}h2"),
        hid,
        t,
        row,
    );
    let gate = g4_linear(
        gb,
        h2,
        &format!("{l}W_gate"),
        hid,
        inter,
        t,
        &format!("{l}gate"),
    );
    let up = g4_linear(
        gb,
        h2,
        &format!("{l}W_up"),
        hid,
        inter,
        t,
        &format!("{l}up"),
    );
    let m = gb.add_persistent_tensor(format!("{l}m"), SynDataType::Bf16, &[inter, t]);
    gb.add_node(
        "gaudium_ga_gelu",
        format!("{l}gelu"),
        &[gate, up],
        &[m],
        &[],
    );
    let mo = g4_linear(
        gb,
        m,
        &format!("{l}W_down"),
        inter,
        hid,
        t,
        &format!("{l}mlp"),
    );
    let pf = g4_norm(gb, mo, &format!("{l}w_pf"), &format!("{l}pf"), hid, t, row);
    let mut xs = gb.add_persistent_tensor(format!("{l}xs"), SynDataType::Bf16, &[hid, t]);
    gb.op_add_bf16(format!("{l}xs_add"), x2, pf, xs);

    if let Some(pli) = io.pli {
        let pd = d.ple;
        let pg = g4_linear(gb, xs, &format!("{l}W_pg"), hid, pd, t, &format!("{l}pg"));
        let pmul = gb.add_persistent_tensor(format!("{l}pm"), SynDataType::Bf16, &[pd, t]);
        gb.add_node(
            "gaudium_ga_gelu",
            format!("{l}pgelu"),
            &[pg, pli],
            &[pmul],
            &[],
        );
        let po = g4_linear(gb, pmul, &format!("{l}W_pp"), pd, hid, t, &format!("{l}pp"));
        let pl = g4_norm(gb, po, &format!("{l}w_pl"), &format!("{l}pl"), hid, t, row);
        let xp = gb.add_persistent_tensor(format!("{l}xp"), SynDataType::Bf16, &[hid, t]);
        gb.op_add_bf16(format!("{l}xp_add"), xs, pl, xp);
        xs = xp;
    }

    let ls = gb.get_or_add_persistent_tensor(format!("{l}ls"), SynDataType::Bf16, &[1, 1]);
    let out = gb.add_persistent_tensor(format!("{l}out"), SynDataType::Bf16, &[hid, t]);
    gb.op_mult_bf16(format!("{l}lscale"), xs, ls, out);
    out
}

pub(super) use crate::engine::qwen3::spec::dspine::split_groups;

/// Splits `x {d, b}` along axis 1 into `b` intermediate columns `{d, 1}`.
pub(super) fn split_cols(
    gb: &mut GraphBuilder,
    x: TensorId,
    dt: SynDataType,
    d: u64,
    b: u64,
    name: &str,
) -> Vec<TensorId> {
    let parts: Vec<TensorId> = (0..b)
        .map(|j| gb.add_intermediate(format!("{name}_c{j}"), dt, &[d, 1]))
        .collect();
    gb.op_split(format!("{name}_split"), x, &parts, 1);
    parts
}

/// Per-slot attention bindings for one batched Gemma 4 decoder pass.
pub(super) struct G4SlotLayerIo {
    pub kv_pfx: String,
    pub cursor: TensorId,
}

/// Batched Gemma 4 decoder layer over `rows = sum ts` stacked columns: norms, projections, and
/// MLPs run once over all rows with intermediate workspace tensors; attention runs per slot on
/// each slot's kept K/V cache or sliding ring (`mark_kept` + `set_noreuse(true)`).
#[allow(clippy::too_many_arguments)]
fn append_g4_layer_batched(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    x: TensorId,
    lpfx: &str,
    slots: &[G4SlotLayerIo],
    glob: bool,
    shared: bool,
    inter_w: u64,
    rope: (TensorId, TensorId),
    pli: Option<TensorId>,
    ts: &[u64],
    rows: u64,
    nch: u64,
    row: bool,
) -> TensorId {
    let bf = SynDataType::Bf16;
    let f32t = SynDataType::Float;
    let hid = d.hid;
    let nh = d.nh;
    let (nkv, dh) = d.heads(glob);
    let gq = nh / nkv;
    let (c, nch_eff) = if glob { (G4_CHUNK, nch) } else { (d.ring, 1) };
    let b_kv = nkv * nch_eff;
    let keqv = glob && d.keqv;
    let (kk, vk) = kv_names(glob);
    let (rc, rs) = rope;

    let h = g4_norm_as(gb, x, &format!("{lpfx}w_in"), &format!("{lpfx}h"), hid, rows, row, true);
    let qg = g4_linear_as(gb, h, &format!("{lpfx}W_qg"), hid, nh * dh, rows, &format!("{lpfx}qg"), true);
    let qgs = split_groups(gb, qg, bf, nh * dh, ts, &format!("{lpfx}qg"));
    let ks = (!shared).then(|| {
        let k = g4_linear_as(gb, h, &format!("{lpfx}W_k"), hid, nkv * dh, rows, &format!("{lpfx}k"), true);
        split_groups(gb, k, bf, nkv * dh, ts, &format!("{lpfx}k"))
    });
    let vs = (!shared && !keqv).then(|| {
        let v = g4_linear_as(gb, h, &format!("{lpfx}W_v"), hid, nkv * dh, rows, &format!("{lpfx}v"), true);
        split_groups(gb, v, bf, nkv * dh, ts, &format!("{lpfx}v"))
    });

    let qn_w = gb.get_or_add_persistent_tensor(format!("{lpfx}qn_w"), f32t, &[dh]);
    let kn_w = (!shared).then(|| gb.get_or_add_persistent_tensor(format!("{lpfx}kn_w"), f32t, &[dh]));

    let mut cores = Vec::with_capacity(slots.len());
    for (j, slot) in slots.iter().enumerate() {
        let st = ts[j];
        let r = gq * st;
        let sp = format!("s{j}_{lpfx}");
        // (a tapped query block is exposed by the trunk: `G4Dims::tap_keep`)
        let qb = gb.add_intermediate(format!("{sp}qb"), bf, &[dh, r, b_kv]);
        let kcache = gb.get_or_add_persistent_tensor(
            format!("{}{kk}", slot.kv_pfx),
            bf,
            &[dh, c, b_kv],
        );
        let vcache = gb.get_or_add_persistent_tensor(
            format!("{}{vk}", slot.kv_pfx),
            bf,
            &[dh, c, b_kv],
        );
        gb.mark_kept(kcache);
        gb.mark_kept(vcache);
        if shared {
            gb.add_node(
                "gaudium_ga_qprep",
                format!("{sp}attn_qprep"),
                &[qgs[j], qn_w, rc, rs, slot.cursor],
                &[qb],
                &u32_params(&[0, 0]),
            );
        } else {
            let mut ins = vec![qgs[j], ks.as_ref().expect("k")[j]];
            if let Some(v_list) = vs.as_ref() {
                ins.push(v_list[j]);
            }
            ins.extend_from_slice(&[qn_w, kn_w.expect("kn_w"), rc, rs, slot.cursor]);
            gb.add_node(
                "gaudium_ga_prep",
                format!("{sp}attn_prep"),
                &ins,
                &[qb, kcache, vcache],
                &u32_params(&[0, u32::from(!glob)]),
            );
        }

        let scores = gb.add_intermediate(format!("{sp}scores"), f32t, &[c, r, b_kv]);
        gb.op_batch_gemm(format!("{sp}qk"), qb, kcache, scores, false, true);
        let pm = gb.add_intermediate(format!("{sp}P"), bf, &[c, r, b_kv]);
        let stats = gb.add_intermediate(format!("{sp}stats"), f32t, &[64, 2, r, b_kv]);
        if glob {
            gb.add_node(
                "gaudium_attn_softmax_chunk",
                format!("{sp}softmax"),
                &[scores, slot.cursor],
                &[pm, stats],
                &u32_params(&[st as u32, nch_eff as u32, 0, 0]),
            );
        } else {
            gb.add_node(
                "gaudium_ga_softmax_ring",
                format!("{sp}softmax"),
                &[scores, slot.cursor],
                &[pm, stats],
                &u32_params(&[st as u32, 0, d.window as u32, 0]),
            );
        }
        let ao_part = gb.add_intermediate(format!("{sp}ao_part"), f32t, &[dh, r, b_kv]);
        gb.op_batch_gemm(format!("{sp}pv"), pm, vcache, ao_part, false, false);
        let ao = gb.add_intermediate(format!("{sp}ao"), f32t, &[dh, r, nkv]);
        gb.add_node(
            "gaudium_ga_combine",
            format!("{sp}combine"),
            &[ao_part, stats],
            &[ao],
            &u32_params(&[nch_eff as u32]),
        );
        let core_j = gb.add_intermediate(format!("{sp}core"), bf, &[nh * dh, st]);
        gb.add_node("gaudium_ga_post", format!("{sp}attn_post"), &[ao], &[core_j], &[]);
        cores.push(core_j);
    }

    let core = gb.add_intermediate(format!("{lpfx}core"), bf, &[nh * dh, rows]);
    gb.op_concat(format!("{lpfx}core_cat"), &cores, core, 1);
    let attn = g4_linear_as(gb, core, &format!("{lpfx}W_o"), nh * dh, hid, rows, &format!("{lpfx}attn"), true);
    let pa = g4_norm_as(gb, attn, &format!("{lpfx}w_pa"), &format!("{lpfx}pa"), hid, rows, row, true);
    let x2 = gb.add_intermediate(format!("{lpfx}x2"), bf, &[hid, rows]);
    gb.op_add_bf16(format!("{lpfx}x2_add"), x, pa, x2);
    let h2 = g4_norm_as(gb, x2, &format!("{lpfx}w_post"), &format!("{lpfx}h2"), hid, rows, row, true);
    let gate = g4_linear_as(gb, h2, &format!("{lpfx}W_gate"), hid, inter_w, rows, &format!("{lpfx}gate"), true);
    let up = g4_linear_as(gb, h2, &format!("{lpfx}W_up"), hid, inter_w, rows, &format!("{lpfx}up"), true);
    let m = gb.add_intermediate(format!("{lpfx}m"), bf, &[inter_w, rows]);
    gb.add_node("gaudium_ga_gelu", format!("{lpfx}gelu"), &[gate, up], &[m], &[]);
    let mo = g4_linear_as(gb, m, &format!("{lpfx}W_down"), inter_w, hid, rows, &format!("{lpfx}mlp"), true);
    let pf = g4_norm_as(gb, mo, &format!("{lpfx}w_pf"), &format!("{lpfx}pf"), hid, rows, row, true);
    let mut xs = gb.add_intermediate(format!("{lpfx}xs"), bf, &[hid, rows]);
    gb.op_add_bf16(format!("{lpfx}xs_add"), x2, pf, xs);

    if let Some(pli) = pli {
        let pd = d.ple;
        let pg = g4_linear_as(gb, xs, &format!("{lpfx}W_pg"), hid, pd, rows, &format!("{lpfx}pg"), true);
        let pmul = gb.add_intermediate(format!("{lpfx}pm"), bf, &[pd, rows]);
        gb.add_node("gaudium_ga_gelu", format!("{lpfx}pgelu"), &[pg, pli], &[pmul], &[]);
        let po = g4_linear_as(gb, pmul, &format!("{lpfx}W_pp"), pd, hid, rows, &format!("{lpfx}pp"), true);
        let pl = g4_norm_as(gb, po, &format!("{lpfx}w_pl"), &format!("{lpfx}pl"), hid, rows, row, true);
        let xp = gb.add_intermediate(format!("{lpfx}xp"), bf, &[hid, rows]);
        gb.op_add_bf16(format!("{lpfx}xp_add"), xs, pl, xp);
        xs = xp;
    }

    let ls = gb.get_or_add_persistent_tensor(format!("{lpfx}ls"), bf, &[1, 1]);
    let out = gb.add_intermediate(format!("{lpfx}out"), bf, &[hid, rows]);
    gb.op_mult_bf16(format!("{lpfx}lscale"), xs, ls, out);
    out
}

/// Appends the scaled embedding gather: `x0 = bf16(table[id] * bf16(sqrt(hidden)))`.
fn append_g4_embed(gb: &mut GraphBuilder, d: &G4Dims, ids: TensorId, t: u64) -> TensorId {
    append_g4_embed_as(gb, d, ids, t, false)
}

fn append_g4_embed_as(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    ids: TensorId,
    t: u64,
    inter: bool,
) -> TensorId {
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[d.hid, d.vocab]);
    let sc = gb.get_or_add_persistent_tensor("embed_scale", SynDataType::Bf16, &[1, 1]);
    let e = g4_tensor(gb, "x0g", SynDataType::Bf16, &[d.hid, t], inter);
    let x0 = g4_tensor(gb, "x0", SynDataType::Bf16, &[d.hid, t], inter);
    gb.op_gather_bf16("embed", table, ids, e, 1);
    gb.op_mult_bf16("embed_scale", e, sc, x0);
    x0
}

/// Appends the per-layer inputs of a pass's `t` rows:
///
/// ```text
/// token part    table[id] * sqrt(ple)                       (one table row holds every layer's block)
/// context part  norm(W_plm x0 * hidden^-0.5) per block of `ple` values
/// pli = bf16(bf16(context + token) * 2^-0.5)
/// ```
///
/// `layer_major`: returns one persistent tensor `ple_out {ple, t, layers}` (a prefill tile: each
/// layer's recipe reads its block). Otherwise one `{ple, t}` workspace view per layer (a step).
pub(crate) fn append_g4_ple(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    x0: TensorId,
    ids: TensorId,
    t: u64,
    row: bool,
    layer_major: bool,
) -> Vec<TensorId> {
    append_g4_ple_as(gb, d, x0, ids, t, row, layer_major, false)
}

fn append_g4_ple_as(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    x0: TensorId,
    ids: TensorId,
    t: u64,
    row: bool,
    layer_major: bool,
    inter: bool,
) -> Vec<TensorId> {
    let pd = d.ple;
    let nl = d.n_layers as u64;
    let pw = pd * nl;
    let bf = SynDataType::Bf16;
    let table = gb.get_or_add_persistent_tensor("ple_table", bf, &[pw, d.vocab]);
    let sc = gb.get_or_add_persistent_tensor("ple_scale", bf, &[1, 1]);
    let ps = gb.get_or_add_persistent_tensor("plm_scale", bf, &[1, 1]);
    let mx = gb.get_or_add_persistent_tensor("ple_mix", bf, &[1, 1]);
    let t0 = g4_tensor(gb, "ple_t0", bf, &[pw, t], inter);
    let tk = g4_tensor(gb, "ple_tok", bf, &[pw, t], inter);
    gb.op_gather_bf16("ple_gather", table, ids, t0, 1);
    gb.op_mult_bf16("ple_tscale", t0, sc, tk);
    let pr = g4_linear_as(gb, x0, "W_plm", d.hid, pw, t, "ple_proj", inter);
    let pp = g4_tensor(gb, "ple_pscaled", bf, &[pw, t], inter);
    gb.op_mult_bf16("ple_pscale", pr, ps, pp);
    // the norm runs over each block of `ple` values: the same memory seen as {ple, layers * t}
    let ppv = g4_view(gb, pp, "ple_pv", bf, &[pd, nl * t]);
    let tkv = g4_view(gb, tk, "ple_tv", bf, &[pd, nl * t]);
    let pn = g4_norm_as(gb, ppv, "w_plm", "ple_pn", pd, nl * t, row, inter);
    let sm = g4_tensor(gb, "ple_sum", bf, &[pd, nl * t], inter);
    let all = g4_tensor(gb, "ple_all", bf, &[pd, nl * t], inter);
    gb.op_add_bf16("ple_add", pn, tkv, sm);
    gb.op_mult_bf16("ple_mixmul", sm, mx, all);
    let o3 = g4_view(gb, all, "ple_o3", bf, &[pd, nl, t]);
    if layer_major {
        let lm = gb.add_persistent_tensor("ple_out", bf, &[pd, t, nl]);
        let tp = TransposeParams {
            permutation: [0, 2, 1, 0, 0],
            tensor_dim: 3,
        };
        gb.add_node(
            "transpose",
            "ple_layer_major",
            &[o3],
            &[lm],
            as_param_bytes(&tp),
        );
        return vec![lm];
    }
    let parts: Vec<TensorId> = (0..nl)
        .map(|l| gb.add_intermediate(format!("ple_part{l}"), bf, &[pd, 1, t]))
        .collect();
    gb.op_split("ple_split", o3, &parts, 1);
    parts
        .iter()
        .enumerate()
        .map(|(l, &p)| g4_view(gb, p, &format!("ple_l{l}"), bf, &[pd, t]))
        .collect()
}

/// Appends the tied `embed_table` projection and optional logit soft cap over `t` final-norm
/// rows, returning `logits {vocab, t}`.
pub(super) fn append_g4_logits_as(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    h_final: TensorId,
    t: u64,
    inter: bool,
) -> TensorId {
    append_g4_logits_parts(gb, d, h_final, t, inter, inter)
}

/// [`append_g4_logits_as`] whose final rows (`logits`, soft-capped when the model caps) are a
/// persistent tensor the host can read back, the uncapped GEMM output staying an intermediate:
/// the batched `K = 0` step's rows, read for a slot that asks for logprobs.
pub(super) fn append_g4_logits_kept(gb: &mut GraphBuilder, d: &G4Dims, h_final: TensorId, t: u64) -> TensorId {
    append_g4_logits_parts(gb, d, h_final, t, true, false)
}

fn append_g4_logits_parts(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    h_final: TensorId,
    t: u64,
    raw_inter: bool,
    out_inter: bool,
) -> TensorId {
    let capped = d.softcap > 0.0;
    let raw_name = if capped { "logits_raw" } else { "logits" };
    let raw_as = if capped { raw_inter } else { out_inter };
    let logits = g4_linear_as(gb, h_final, "embed_table", d.hid, d.vocab, t, raw_name, raw_as);
    if capped {
        let c = g4_tensor(gb, "logits", SynDataType::Bf16, &[d.vocab, t], out_inter);
        gb.add_node(
            "gaudium_ga_softcap",
            "softcap",
            &[logits],
            &[c],
            &d.softcap.to_le_bytes(),
        );
        c
    } else {
        logits
    }
}

/// Appends the readout of `t` final-norm rows: tied lm_head GEMM, logit soft cap, arg-max.
/// Returns `(logits, tokens)`.
fn append_g4_head(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    h_final: TensorId,
    t: u64,
) -> (TensorId, TensorId) {
    let logits = append_g4_logits_as(gb, d, h_final, t, false);
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, t]);
    gb.add_node("gaudium_ga_argmax", "argmax", &[logits], &[tokens], &[]);
    (logits, tokens)
}

/// Appends the on-card sampled readout of `t` final-norm rows: tied lm_head GEMM, optional logit
/// soft cap, and `engine::sampler` Gumbel-max at `base[0] + off + row` (`role = 0`).
/// Returns `(logits, tokens)`.
fn append_g4_head_samp(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    h_final: TensorId,
    t: u64,
    base: TensorId,
    off: u32,
) -> (TensorId, TensorId) {
    let logits = append_g4_logits_as(gb, d, h_final, t, false);
    let at = crate::engine::sampler::SamplerAt { base, off, role: 0 };
    let tokens = crate::engine::sampler::append_sampler(gb, logits, d.vocab, t, &at, "tokens");
    (logits, tokens)
}

fn record_elfs(gb: &mut GraphBuilder, elf_hashes: &[(String, String)]) {
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
}

/// Prefill tile front end `g_g4_embed_T{t}`: `ids {t}` -> `x0 {hid, t}` and, for a model with
/// per-layer inputs, `ple_out {ple, t, layers}`.
pub fn build_embed_graph(d: &G4Dims, t: u64, elf_hashes: &[(String, String)]) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_g4_embed_T{t}"));
    record_elfs(&mut gb, elf_hashes);
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[t]);
    let x0 = append_g4_embed(&mut gb, d, ids, t);
    if d.ple > 0 {
        let _ = append_g4_ple(&mut gb, d, x0, ids, t, d.norm.row_norm(true), true);
    }
    gb
}

/// Generic single-layer prefill recipe of one layer kind: `g_g4_<kind>_T{t}[_C{nch}]`.
pub fn build_layer_graph(
    d: &G4Dims,
    kind: G4LayerKind,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let glob = kind.is_global();
    let name = if glob {
        format!("g_g4_{}_T{t}_C{nch}", kind.tag())
    } else {
        format!("g_g4_{}_T{t}", kind.tag())
    };
    let mut gb = g4_graph(d, name, elf_hashes);
    let x_in = gb.add_persistent_tensor("x_in", SynDataType::Bf16, &[d.hid, t]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let (rc_name, rs_name) = rope_names(glob);
    let rw = d.rope_width(glob);
    let rope_c = gb.add_persistent_tensor(rc_name, SynDataType::Float, &[rw, lmax]);
    let rope_s = gb.add_persistent_tensor(rs_name, SynDataType::Float, &[rw, lmax]);
    let pli =
        (d.ple > 0).then(|| gb.add_persistent_tensor("L_pli", SynDataType::Bf16, &[d.ple, t]));
    let io = G4LayerIo {
        lpfx: "L_",
        kv_pfx: "L_",
        cursor,
        rope_c,
        rope_s,
        pli,
        ext: None,
        kv_only: false,
    };
    let inter = if kind.is_shared() {
        d.inter_shared
    } else {
        d.inter
    };
    let _ = append_g4_layer(
        &mut gb,
        d,
        x_in,
        &io,
        glob,
        kind.is_shared(),
        inter,
        t,
        nch,
        d.norm.row_norm(true),
    );
    gb
}

/// A sliding layer of a tile with image rows (`g_g4_sx_T{t}`: each row also attends the rest
/// of its image block, `ext`) or the key / value write of a sliding layer alone (`g_g4_skv_T{t}`:
/// a later tile's keys into the ring before an earlier tile's block attends them). Only the
/// sizes whose decoder lets image rows attend both ways (`use_bidirectional_attention: vision`)
/// build them; they have keys in every layer.
pub fn build_sliding_vis_graph(
    d: &G4Dims,
    t: u64,
    lmax: u64,
    kv_only: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let name = if kv_only {
        format!("g_g4_skv_T{t}")
    } else {
        format!("g_g4_sx_T{t}")
    };
    let mut gb = g4_graph(d, name, elf_hashes);
    let x_in = gb.add_persistent_tensor("x_in", SynDataType::Bf16, &[d.hid, t]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let (rc_name, rs_name) = rope_names(false);
    let rw = d.rope_width(false);
    let rope_c = gb.add_persistent_tensor(rc_name, SynDataType::Float, &[rw, lmax]);
    let rope_s = gb.add_persistent_tensor(rs_name, SynDataType::Float, &[rw, lmax]);
    let ext = (!kv_only).then(|| gb.add_persistent_tensor("ext", SynDataType::Int32, &[t]));
    let io = G4LayerIo {
        lpfx: "L_",
        kv_pfx: "L_",
        cursor,
        rope_c,
        rope_s,
        pli: None,
        ext,
        kv_only,
    };
    let _ = append_g4_layer(
        &mut gb,
        d,
        x_in,
        &io,
        false,
        false,
        d.inter,
        t,
        1,
        d.norm.row_norm(true),
    );
    gb
}

/// Final norm over a prefill tile `g_g4_final_T{t}`: `x_in {hid, t}` -> `h_final {hid, t}`.
pub fn build_final_graph(d: &G4Dims, t: u64, elf_hashes: &[(String, String)]) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_g4_final_T{t}"));
    record_elfs(&mut gb, elf_hashes);
    let x_in = gb.add_persistent_tensor("x_in", SynDataType::Bf16, &[d.hid, t]);
    let _ = g4_norm(
        &mut gb,
        x_in,
        "w_final",
        "h_final",
        d.hid,
        t,
        d.norm.row_norm(true),
    );
    gb
}

/// One-row readout `g_g4_head_T1`: `h_in {hid, 1}` (a final-norm row) -> `logits`, `tokens`.
pub fn build_head_graph(d: &G4Dims, elf_hashes: &[(String, String)]) -> GraphBuilder {
    let mut gb = GraphBuilder::new("g_g4_head_T1");
    record_elfs(&mut gb, elf_hashes);
    let h_in = gb.add_persistent_tensor("h_in", SynDataType::Bf16, &[d.hid, 1]);
    let _ = append_g4_head(&mut gb, d, h_in, 1);
    gb
}

/// On-card sampled one-row readout `g_g4_shead_T1`: `h_in {hid, 1}` -> `logits`, `tokens`
/// sampled at sequence index `samp_pos0[0]`.
pub fn build_head_samp_graph(d: &G4Dims, elf_hashes: &[(String, String)]) -> GraphBuilder {
    let mut gb = GraphBuilder::new("g_g4_shead_T1");
    record_elfs(&mut gb, elf_hashes);
    let h_in = gb.add_persistent_tensor("h_in", SynDataType::Bf16, &[d.hid, 1]);
    let pos0 = gb.get_or_add_persistent_tensor(
        crate::engine::sampler::SAMP_POS0,
        SynDataType::Int32,
        &[1],
    );
    let _ = append_g4_head_samp(&mut gb, d, h_in, 1, pos0, 0);
    gb
}

/// Monolithic decode step `g_g4_step_C{nch}` (one row): embedding, per-layer inputs, every layer,
/// final norm, readout. `nch`: chunks of the global caches the step reads (its bucket).
pub fn build_step_graph(
    d: &G4Dims,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let mut gb = g4_graph(d, format!("g_g4_step_C{nch}"), elf_hashes);
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[1]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let (h_final, _) = append_g4_trunk(&mut gb, d, ids, cursor, lmax, nch, 1);
    let _ = append_g4_head(&mut gb, d, h_final, 1);
    gb
}

/// On-card sampled monolithic decode step `g_g4_sstep_C{nch}` (one row): identical trunk to
/// [`build_step_graph`], with `engine::sampler` at `cursor[0]` in place of arg-max.
pub fn build_step_samp_graph(
    d: &G4Dims,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let mut gb = g4_graph(d, format!("g_g4_sstep_C{nch}"), elf_hashes);
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[1]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let (h_final, _) = append_g4_trunk(&mut gb, d, ids, cursor, lmax, nch, 1);
    let _ = append_g4_head_samp(&mut gb, d, h_final, 1, cursor, 0);
    gb
}

/// Appends the whole decoder over `t` rows at positions `cursor + row`: embedding, per-layer
/// inputs, every layer (each writing its rows into its ring / cache), final norm. Returns
/// `(h_final {hid, t}, [rope_c, rope_s, rope_sc, rope_ss])` (the sliding tables when present).
fn append_g4_trunk(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    ids: TensorId,
    cursor: TensorId,
    lmax: u64,
    nch: u64,
    t: u64,
) -> (TensorId, G4Rope) {
    let row = d.norm.row_norm(false);
    let f32t = SynDataType::Float;
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", f32t, &[d.rope_width(true), lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", f32t, &[d.rope_width(true), lmax]);
    let has_sliding = (0..d.n_layers).any(|l| !d.is_global(l));
    let sliding_rope = has_sliding.then(|| {
        (
            gb.get_or_add_persistent_tensor("rope_sc", f32t, &[d.rope_width(false), lmax]),
            gb.get_or_add_persistent_tensor("rope_ss", f32t, &[d.rope_width(false), lmax]),
        )
    });

    let mut x = append_g4_embed(gb, d, ids, t);
    let pli = if d.ple > 0 {
        append_g4_ple(gb, d, x, ids, t, row, false)
    } else {
        Vec::new()
    };
    for l in 0..d.n_layers {
        let glob = d.is_global(l);
        let lpfx = format!("L{l}_");
        let kv_pfx = format!("L{}_", d.kv_source(l));
        let (rc, rs) = if glob {
            (rope_c, rope_s)
        } else {
            sliding_rope.expect("sliding tables declared")
        };
        let io = G4LayerIo {
            lpfx: &lpfx,
            kv_pfx: &kv_pfx,
            cursor,
            rope_c: rc,
            rope_s: rs,
            pli: pli.get(l).copied(),
            ext: None,
            kv_only: false,
        };
        x = append_g4_layer(
            gb,
            d,
            x,
            &io,
            glob,
            d.is_shared(l),
            d.layer_inter(l),
            t,
            nch,
            row,
        );
        // steering: the layer's rows with the direction projected out feed the next layer
        // (`L<l>_out` stays the row before the projection)
        if let Some(at) = d.steer.as_ref().filter(|at| at.layer == l) {
            x = steer_rt::append(gb, at, d.hid, x, t, &format!("L{l}_sto"));
        }
    }
    let h_final = g4_norm(gb, x, "w_final", "h_final", d.hid, t, row);
    (
        h_final,
        G4Rope {
            global: (rope_c, rope_s),
            sliding: sliding_rope,
        },
    )
}

/// Batched Gemma 4 decoder trunk over `ts.len()` slots (`ts[j]` rows each, `rows = sum ts`
/// stacked columns). Every internal activation is an intermediate workspace tensor and every
/// slot's K/V cache or sliding ring (`s{j}_L{src}_*`) is marked kept (`set_noreuse(true)` must be
/// set on `gb`). Returns `(h_final {hid, rows}, layer_outputs)`.
pub(super) fn append_g4_trunk_batched(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    ids: TensorId,
    cursors: &[TensorId],
    ts: &[u64],
    lmax: u64,
    nch: u64,
) -> (TensorId, Vec<TensorId>) {
    let rows: u64 = ts.iter().sum();
    let row = d.norm.row_norm(false);
    let f32t = SynDataType::Float;
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", f32t, &[d.rope_width(true), lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", f32t, &[d.rope_width(true), lmax]);
    let has_sliding = (0..d.n_layers).any(|l| !d.is_global(l));
    let sliding_rope = has_sliding.then(|| {
        (
            gb.get_or_add_persistent_tensor("rope_sc", f32t, &[d.rope_width(false), lmax]),
            gb.get_or_add_persistent_tensor("rope_ss", f32t, &[d.rope_width(false), lmax]),
        )
    });

    let mut x = append_g4_embed_as(gb, d, ids, rows, true);
    let pli = if d.ple > 0 {
        append_g4_ple_as(gb, d, x, ids, rows, row, false, true)
    } else {
        Vec::new()
    };
    let mut layer_out = Vec::with_capacity(d.n_layers);
    for l in 0..d.n_layers {
        let glob = d.is_global(l);
        let lpfx = format!("L{l}_");
        let kv_src = d.kv_source(l);
        assert!(crate::verified::g4l_kv_source_valid(
            l as u64,
            d.first_shared as u64,
            kv_src as u64,
            d.is_global(l) == d.is_global(kv_src),
        ));
        let slots: Vec<G4SlotLayerIo> = cursors
            .iter()
            .enumerate()
            .map(|(j, &cursor)| G4SlotLayerIo {
                kv_pfx: format!("s{j}_L{kv_src}_"),
                cursor,
            })
            .collect();
        let rope = if glob {
            (rope_c, rope_s)
        } else {
            sliding_rope.expect("sliding tables declared")
        };
        x = append_g4_layer_batched(
            gb,
            d,
            x,
            &lpfx,
            &slots,
            glob,
            d.is_shared(l),
            d.layer_inter(l),
            rope,
            pli.get(l).copied(),
            ts,
            rows,
            nch,
            row,
        );
        layer_out.push(x);
        // steering: each slot's rows with the direction projected out at its lane's dose feed the
        // next layer (`L<l>_out`, the rows before the projection, stays what a tap reads)
        if let Some(at) = d.steer.as_ref().filter(|at| at.layer == l) {
            assert!(ts.iter().all(|&r| r == ts[0]), "the projection of the lanes takes the same rows in every slot: {ts:?}");
            x = steer_rt::append_slots(gb, at, d.hid, x, ts.len() as u64, rows, &format!("L{l}_sto"));
        }
    }
    let h_final = g4_norm_as(gb, x, "w_final", "h_final", d.hid, rows, row, true);
    // step taps: the tapped tensors (the rows every slot shares, each slot's own query block)
    // become persistent; without taps nothing changes
    gb.expose(&crate::engine::insight::exposed_names(&d.tap_keep, &lanes_rt::tap_prefixes(ts.len())));
    (h_final, layer_out)
}

/// RoPE table tensors of a graph that holds the whole decoder.
struct G4Rope {
    global: (TensorId, TensorId),
    sliding: Option<(TensorId, TensorId)>,
}

// ----------------------------------------------------------------------------
// Tensor roles (which arena a graph tensor's buffer belongs to)
// ----------------------------------------------------------------------------

const GLOBAL_WEIGHTS: &[&str] = &[
    "embed_table",
    "embed_scale",
    "w_final",
    "rope_c",
    "rope_s",
    "rope_sc",
    "rope_ss",
    "ple_table",
    "ple_scale",
    "W_plm",
    "plm_scale",
    "ple_mix",
    "w_plm",
];

const LAYER_WEIGHTS: &[&str] = &[
    "w_in", "w_pa", "w_post", "w_pf", "ls", "W_qg", "W_k", "W_v", "qn_w", "kn_w", "W_o", "W_gate",
    "W_up", "W_down", "W_pg", "W_pp", "w_pl",
];

const KV_SUFFIXES: &[&str] = &["kcache", "vcache", "kring", "vring"];

/// Splits `"L12_W_qg"` into `(Some(12), "W_qg")` and the generic `"L_W_qg"` into `(None, "W_qg")`.
fn split_layer_name(name: &str) -> Option<(Option<usize>, &str)> {
    let rest = name.strip_prefix('L')?;
    let sep = rest.find('_')?;
    let idx = &rest[..sep];
    if idx.is_empty() {
        return Some((None, &rest[sep + 1..]));
    }
    if idx.chars().all(|c| c.is_ascii_digit()) {
        return Some((idx.parse().ok(), &rest[sep + 1..]));
    }
    None
}

fn is_weight_name(name: &str) -> bool {
    GLOBAL_WEIGHTS.contains(&name)
        || name == steer_rt::STEER_R
        || spec::is_spec_weight(name)
        || split_layer_name(name)
            .is_some_and(|(_, what)| LAYER_WEIGHTS.contains(&what) || is_fp8_aux_suffix(what))
}

fn is_kv_name(name: &str) -> bool {
    split_layer_name(name).is_some_and(|(_, what)| KV_SUFFIXES.contains(&what))
}

/// Tensors of a prefill recipe that the driver binds to buffers of its own (not shared scratch).
fn is_prefill_special(name: &str) -> bool {
    matches!(
        name,
        "x_in" | "L_out" | "cursor" | "ids" | "x0" | "ple_out" | "L_pli" | "h_final" | "h_in"
    ) || name == steer_rt::STEER_DOSE
}

/// One buffer of `bytes` out of a sealed arena: it starts on the arena's step (`g4v_arena_step`)
/// and takes what `g4v_take_bytes` says (at least one step), which the plan's `g4v_part_bytes`
/// holds.
fn arena_take(arena: &mut HbmArena, bytes: u64) -> Result<u64, String> {
    let (addr, _off) = arena
        .suballoc(g4v_take_bytes(bytes), g4v_arena_step())
        .map_err(|e| format!("arena suballoc: {e}"))?;
    Ok(addr)
}

/// Bytes of the prefill cursor buffer (one `i32`, given a whole buffer).
const PF_CURSOR_BYTES: u64 = 256;

fn gib(b: u64) -> f64 {
    b as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// Exact device-memory plan of one configuration, computed from the graphs before any allocation.
#[derive(Debug, Clone, Default)]
struct G4Plan {
    weights: BTreeMap<String, u64>,
    /// Global layers' K / V caches (grow with the context).
    kv: BTreeMap<String, u64>,
    /// Sliding layers' K / V rings (bounded).
    rings: BTreeMap<String, u64>,
    step_acts: BTreeMap<String, u64>,
    pf_scratch: BTreeMap<String, u64>,
    pf_x_bytes: u64,
    pf_ids_bytes: u64,
    pf_ple_bytes: u64,
    pf_hfin_bytes: u64,
    /// Image input: the image path's own weights and activations.
    vis: Option<vision::run::G4vPlan>,
    /// Audio input: the encoder's own weights and activations.
    aud: Option<audio::run::G4aPlan>,
    /// Image input: the tiles of a prefill unit beyond the first (two layer buffers, ids, cursor
    /// and extension table each).
    unit_extra: u64,
    /// Step taps: the buffers a NIC core reads, each with its room in `step_acts`.
    tap_lens: crate::engine::insight::CoreRead,
}

impl G4Plan {
    fn build(
        d: &G4Dims,
        max_ctx: u64,
        max_chunks: u64,
        tile: u64,
        sp: Option<&spec::G4SpecCfg>,
        vis: Option<&units::VisLoad>,
        aud: Option<&audio::run::G4aGeo>,
    ) -> Self {
        let mut p = Self::default();
        p.aud = aud.map(|a| a.plan_bytes());
        let step = build_step_graph(d, max_ctx, max_chunks, &[]);
        for (name, _dt, _dims, bytes) in step.persistent_tensor_specs() {
            if is_weight_name(&name) {
                p.weights.insert(name, bytes);
            } else if is_kv_name(&name) {
                if name.ends_with("ring") {
                    p.rings.insert(name, bytes);
                } else {
                    p.kv.insert(name, bytes);
                }
            } else {
                p.step_acts.insert(name, bytes);
            }
        }
        // the enqueue-ahead step's second cursor (its first step reads `cursor`)
        p.step_acts.insert("cursor_b".into(), 4);
        // on-card sampler parameter tensors (4 small scalars in the step activation arena)
        if crate::engine::sampler::vocab_supported(d.vocab) {
            for (name, bytes) in crate::engine::sampler::sampler_param_specs() {
                p.step_acts.insert(name.to_string(), bytes);
            }
        }
        let mut graphs = vec![
            build_embed_graph(d, tile, &[]),
            build_final_graph(d, tile, &[]),
            build_head_graph(d, &[]),
        ];
        for kind in d.kinds() {
            graphs.push(build_layer_graph(d, kind, tile, max_ctx, max_chunks, &[]));
        }
        // steering: a tile's rows before the projection (`steer_x`)
        graphs.extend(steer_rt::build_tile_graph(d, tile));
        if let Some(v) = vis {
            // the embedding stage of image rows (its `vis_feat` is the request's feature buffer)
            // and the two-way block recipes
            graphs.extend(v.sizing_graphs(d, tile, max_ctx));
            p.vis = Some(v.geo.plan_bytes());
            p.unit_extra = v.unit_tiles.saturating_sub(1);
        }
        for gb in &graphs {
            for (name, _dt, _dims, bytes) in gb.persistent_tensor_specs() {
                if is_prefill_special(&name) || is_weight_name(&name) || is_kv_name(&name) {
                    continue;
                }
                let e = p.pf_scratch.entry(name).or_insert(0);
                *e = (*e).max(bytes);
            }
        }
        if let Some(sc) = sp {
            // the speculative step and first-block recipes: drafter weights and tables, and the
            // activations of the widest verify (same names as the one-row step, more rows)
            for gb in sc.sizing_graphs(d, max_ctx, max_chunks) {
                for (name, _dt, _dims, bytes) in gb.persistent_tensor_specs() {
                    if spec::is_bound_tensor(&name) || is_kv_name(&name) {
                        continue;
                    }
                    let map = if spec::is_spec_state(&name) {
                        // a block drafter's context: bounded rings, caches of the context's length
                        if name.ends_with("ring") {
                            &mut p.rings
                        } else {
                            &mut p.kv
                        }
                    } else if is_weight_name(&name) {
                        &mut p.weights
                    } else {
                        &mut p.step_acts
                    };
                    let e = map.entry(name).or_insert(0);
                    *e = (*e).max(bytes);
                }
            }
            for (name, bytes) in sc.table_bytes() {
                p.weights.insert(name, bytes);
            }
            for (name, bytes) in sc.state_bytes() {
                p.step_acts.insert(name, bytes);
            }
        }
        p.pf_x_bytes = d.hid * tile * 2;
        p.pf_ids_bytes = tile * 4;
        p.pf_ple_bytes = d.ple * tile * (d.n_layers as u64) * 2;
        p.pf_hfin_bytes = d.hid * tile * 2;
        p
    }

    fn sum(m: &BTreeMap<String, u64>) -> u64 {
        m.values().map(|&b| g4v_part_bytes(b)).sum()
    }

    fn weights_bytes(&self) -> u64 {
        Self::sum(&self.weights)
            + self.vis.as_ref().map_or(0, |v| v.weights_bytes())
            + self.aud.as_ref().map_or(0, |a| a.weights_bytes())
    }

    fn kv_bytes(&self) -> u64 {
        Self::sum(&self.kv)
    }

    fn ring_bytes(&self) -> u64 {
        Self::sum(&self.rings)
    }

    fn act_bytes_with_step(&self, step_acts: u64) -> u64 {
        step_acts
            + Self::sum(&self.pf_scratch)
            + 2 * g4v_part_bytes(self.pf_x_bytes)
            + g4v_part_bytes(self.pf_ids_bytes)
            + g4v_part_bytes(PF_CURSOR_BYTES)
            + g4v_part_bytes(self.pf_ple_bytes)
            + g4v_part_bytes(self.pf_hfin_bytes)
            + self.vis.as_ref().map_or(0, |v| v.act_bytes())
            + self.aud.as_ref().map_or(0, |a| a.act_bytes())
            + units::unit_bytes(self.unit_extra, self.pf_x_bytes, self.pf_ids_bytes)
    }

    fn act_bytes(&self) -> u64 {
        self.act_bytes_with_step(Self::sum(&self.step_acts))
    }

    fn act_bytes_without_sp(&self, sp_specs: &[(String, u64)]) -> u64 {
        let base_step: u64 = self
            .step_acts
            .iter()
            .filter(|(name, _)| !sp_specs.iter().any(|(sp, _)| sp == *name))
            .map(|(_, &b)| g4v_part_bytes(b))
            .sum();
        self.act_bytes_with_step(base_step)
    }

    fn total(&self, ws_bytes: u64) -> u64 {
        self.weights_bytes()
            .saturating_add(self.kv_bytes())
            .saturating_add(self.ring_bytes())
            .saturating_add(self.act_bytes())
            .saturating_add(ws_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    fn mem_report(
        &self,
        ws_bytes: u64,
        has_spec: bool,
        model_name: &str,
        d: &G4Dims,
        max_ctx: u64,
        prefill_tile: u64,
        spec_method: Option<&str>,
        vis_geo: Option<&vision::run::G4vGeo>,
        aud_geo: Option<&audio::run::G4aGeo>,
    ) -> crate::engine::mem_report::MemReport {
        self.mem_report_with_lanes(
            ws_bytes,
            has_spec,
            model_name,
            d,
            max_ctx,
            prefill_tile,
            spec_method,
            vis_geo,
            aud_geo,
            1,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn mem_report_with_lanes(
        &self,
        ws_bytes: u64,
        has_spec: bool,
        model_name: &str,
        d: &G4Dims,
        max_ctx: u64,
        prefill_tile: u64,
        spec_method: Option<&str>,
        vis_geo: Option<&vision::run::G4vGeo>,
        aud_geo: Option<&audio::run::G4aGeo>,
        n_lanes: usize,
        lane_plan: Option<&lanes_rt::G4LanePlan>,
    ) -> crate::engine::mem_report::MemReport {
        use crate::engine::mem_report::{
            gemma4_kv_part, gemma4_ring_part, gemma4_step_act_part, gemma4_weight_part, MemReport,
        };
        let mut r = MemReport::new();
        r.add_classified_map(HbmCat::CatWeights, &self.weights, gemma4_weight_part);
        r.add_classified_map(HbmCat::CatKv, &self.kv, gemma4_kv_part);
        r.add_classified_map(HbmCat::CatCheckpoints, &self.rings, gemma4_ring_part);
        for _lane in 1..n_lanes {
            for (name, &bytes) in &self.kv {
                let part = if spec::is_spec_state(name) {
                    Some("kv-drafter-lanes")
                } else {
                    gemma4_kv_part(name)
                };
                r.add_classified(HbmCat::CatKv, part, name, g4v_part_bytes(bytes));
            }
            for (name, &bytes) in &self.rings {
                let part = if spec::is_spec_state(name) {
                    Some("rings-drafter-lanes")
                } else {
                    gemma4_ring_part(name)
                };
                r.add_classified(HbmCat::CatCheckpoints, part, name, g4v_part_bytes(bytes));
            }
        }
        for (name, &bytes) in &self.pf_scratch {
            let b = g4v_part_bytes(bytes);
            if name.starts_with("vis_") || name == "ext" {
                r.add(HbmCat::CatOther, "vision", name, b);
            } else {
                r.add(HbmCat::CatScratch, "prefill-scratch", name, b);
            }
        }
        r.add_map(HbmCat::CatOther, &self.step_acts, |name| {
            gemma4_step_act_part(name, has_spec)
        });
        let pf_x = g4v_part_bytes(self.pf_x_bytes);
        let pf_ids = g4v_part_bytes(self.pf_ids_bytes);
        let pf_cur = g4v_part_bytes(PF_CURSOR_BYTES);
        r.add(HbmCat::CatOther, "prefill", "tile rows", pf_x);
        r.add(HbmCat::CatOther, "prefill", "tile rows", pf_x);
        r.add(HbmCat::CatOther, "prefill", "tile ids", pf_ids);
        r.add(HbmCat::CatOther, "prefill", "tile cursor", pf_cur);
        r.add(
            HbmCat::CatOther,
            "prefill",
            "tile ple",
            g4v_part_bytes(self.pf_ple_bytes),
        );
        r.add(
            HbmCat::CatOther,
            "prefill",
            "tile final",
            g4v_part_bytes(self.pf_hfin_bytes),
        );
        for _ in 0..self.unit_extra {
            r.add(HbmCat::CatOther, "vision", "unit tile rows", pf_x);
            r.add(HbmCat::CatOther, "vision", "unit tile rows", pf_x);
            r.add(HbmCat::CatOther, "vision", "unit tile ids", pf_ids);
            r.add(HbmCat::CatOther, "vision", "unit tile cursor", pf_cur);
            r.add(HbmCat::CatOther, "vision", "unit tile ext", pf_ids);
        }
        if let Some(vp) = &self.vis {
            r.add_map(HbmCat::CatOther, &vp.weights, |_| "vision");
            r.add_map(HbmCat::CatOther, &vp.acts, |_| "vision");
            if vp.x_bytes > 0 {
                let xb = g4v_part_bytes(vp.x_bytes);
                r.add(HbmCat::CatOther, "vision", "block rows A", xb);
                r.add(HbmCat::CatOther, "vision", "block rows B", xb);
            }
            if let Some(vg) = vis_geo {
                r.set_source(
                    "vision",
                    format!(
                        "{:?} vision path, up to {} soft tokens: weights {:.2} GiB + activations {:.2} GiB",
                        vg.d.kind,
                        vg.max_tokens,
                        gib(vp.weights_bytes()),
                        gib(vp.act_bytes())
                    ),
                );
            }
        }
        if let Some(ap) = &self.aud {
            r.add_map(HbmCat::CatOther, &ap.weights, |_| "audio");
            r.add_map(HbmCat::CatOther, &ap.acts, |_| "audio");
            let xb = g4v_part_bytes(ap.x_bytes);
            r.add(HbmCat::CatOther, "audio", "encoder rows A", xb);
            r.add(HbmCat::CatOther, "audio", "encoder rows B", xb);
            if let Some(ag) = aud_geo {
                r.set_source(
                    "audio",
                    format!(
                        "audio encoder, up to {} soft tokens: weights {:.2} GiB + activations {:.2} GiB",
                        ag.budget.request_tokens,
                        gib(ap.weights_bytes()),
                        gib(ap.act_bytes())
                    ),
                );
            }
        }
        if let Some(lp) = lane_plan {
            for (name, &bytes) in &lp.specs.act_specs {
                let part = crate::engine::mem_report::tap_part(name).unwrap_or("lanes");
                r.add(HbmCat::CatOther, part, name, g4v_part_bytes(bytes));
            }
            for (name, bytes) in &lp.specs.io_specs {
                r.add(HbmCat::CatOther, "lanes", name, g4v_part_bytes(*bytes));
            }
            for _ in 0..lp.specs.extra_sp_copies() {
                for (name, bytes) in &lp.specs.sp_lane_specs {
                    r.add(HbmCat::CatOther, "lanes", name, g4v_part_bytes(*bytes));
                }
            }
            r.set_source(
                "lanes",
                format!("{n_lanes} lanes: batched decode I/O and lane step buffers at {max_ctx} tokens"),
            );
        }
        r.add(
            HbmCat::CatOther,
            "workspace",
            "shared recipe workspace",
            ws_bytes,
        );
        r.set_source(
            "target",
            format!(
                "{model_name}, {} weights, BF16 K/V",
                if d.fp8 { "FP8" } else { "BF16" }
            ),
        );
        if !self.rings.is_empty() {
            r.set_source(
                "rings",
                format!("sliding-window K/V rings ({} slots for window {})", d.ring, d.window),
            );
        }
        r.set_source(
            "prefill-scratch",
            format!("prefill layer scratch of a {prefill_tile}-row tile at {max_ctx} tokens"),
        );
        if has_spec {
            r.set_source(
                "verify",
                format!("verify rows of the speculative step at {max_ctx} tokens"),
            );
            if let Some(m) = spec_method {
                r.set_source("drafter", format!("{m} drafter"));
            }
        } else {
            r.set_source(
                "activations",
                format!("single-row decode step and readout at {max_ctx} tokens"),
            );
        }
        r
    }
}

/// Host-only itemised device-memory report and verified plan total of a Gemma 4 configuration.
pub fn hbm_plan_report(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
    norm: G4NormMode,
) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    let max_ctx = align_up(max_ctx.max(G4_CHUNK), G4_CHUNK);
    let tile = prefill_tile.clamp(1, G4_MAX_PREFILL_TILE);
    let d = G4Dims::from_spec(spec, tile, norm)?;
    let p = G4Plan::build(&d, max_ctx, max_ctx / G4_CHUNK, tile, None, None, None);
    let ws = MIN_SHARED_WORKSPACE_BYTES;
    let report = p.mem_report(ws, false, "gemma4", &d, max_ctx, tile, None, None, None);
    Ok((report, p.total(ws)))
}

/// Host-only device-memory plan of a Gemma 4 configuration, in bytes:
/// `[weights + tables, global K/V caches, sliding rings, activations]` (the shared recipe
/// workspace comes on top). Exactly what `Gemma4Engine::load` allocates for the same inputs.
pub fn hbm_plan_bytes(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
    norm: G4NormMode,
) -> Result<[u64; 4], String> {
    let max_ctx = align_up(max_ctx.max(G4_CHUNK), G4_CHUNK);
    let tile = prefill_tile.clamp(1, G4_MAX_PREFILL_TILE);
    let d = G4Dims::from_spec(spec, tile, norm)?;
    let p = G4Plan::build(&d, max_ctx, max_ctx / G4_CHUNK, tile, None, None, None);
    Ok([
        p.weights_bytes(),
        p.kv_bytes(),
        p.ring_bytes(),
        p.act_bytes(),
    ])
}

/// The family's temperature draw over a `vocab`-wide row: coupled, with the drafter's truncation,
/// on every backend so a seeded request draws the same tokens.
pub(crate) fn draw_params(params: &GenParams, vocab: u64) -> crate::sampler::DevSampleParams {
    SampleParams {
        temperature: params.temperature,
        top_k: params.top_k,
        top_p: params.top_p,
        min_p: params.min_p,
        seed: params.seed,
        coupled: true,
        draft_trunc: true,
    }
    .to_dev(vocab)
}

/// Reads `max_position_embeddings` and the generation config's extra end-of-sequence ids.
pub(crate) fn read_model_limits(cfg: &EngineConfig) -> (u64, Vec<i32>) {
    let mut max_pos = 0u64;
    if let Ok(txt) = std::fs::read_to_string(cfg.model_dir.join("config.json")) {
        if let Ok(root) = parse_json(&txt) {
            let tc = root.get("text_config").unwrap_or(&root);
            max_pos = tc
                .get("max_position_embeddings")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0);
        }
    }
    let mut eos = Vec::new();
    if let Ok(txt) = std::fs::read_to_string(cfg.model_dir.join("generation_config.json")) {
        if let Ok(root) = parse_json(&txt) {
            if let Some(v) = root.get("eos_token_id") {
                if let Some(id) = v.as_i64() {
                    eos.push(id as i32);
                } else if let Some(arr) = v.as_array() {
                    eos.extend(arr.iter().filter_map(JsonValue::as_i64).map(|x| x as i32));
                }
            }
        }
    }
    (max_pos, eos)
}

// ============================================================================
// Live Gaudi 2 Gemma 4 engine
// ============================================================================

/// Live Intel Gaudi 2 execution engine for Gemma 4 text decoders (BF16 or FP8 weights; `K = 0`
/// or speculative with the size's own drafter).
///
/// Field declaration order ensures all `CompiledRecipe`s and `PinnedBuf`s are dropped
/// **before** `dev: HpuDevice` (which drains all streams and releases the device).
pub struct Gemma4Engine {
    spec: ModelSpec,
    dims: G4Dims,
    max_ctx: u64,
    max_chunks: u64,
    prefill_tile: u64,
    eos_ids: Vec<i32>,
    verbose: bool,
    driver_version: String,
    cache: RecipeCache,
    elf_hashes: Vec<(String, String)>,
    /// On-card Gumbel-max sampler kernels are installed and `vocab` is 128-aligned.
    samp_ready: bool,
    /// Trunk kernels plus sampler kernels (fingerprints for `g_g4_shead_T1` / `g_g4_sstep_C*`).
    samp_elf_hashes: Vec<(String, String)>,

    // Recipes (must drop before `dev`)
    head: CompiledRecipe,
    head_samp: Option<CompiledRecipe>,
    step_recipes: BTreeMap<u64, CompiledRecipe>,      // bucket (chunks)
    step_samp_recipes: BTreeMap<u64, CompiledRecipe>, // bucket (chunks)
    /// Enqueue-ahead bindings per bucket: parity 1 reads the token parity 0 wrote (and the
    /// second cursor), so a step can be queued before its predecessor's token is read back.
    step_fb: BTreeMap<u64, [PreparedLaunch; 2]>,
    step_samp_fb: BTreeMap<u64, [PreparedLaunch; 2]>,
    /// Step taps: the single stream's tapped step tensors (empty without taps), and the step
    /// launches bound to their further buffers: `(sampled, bucket)` -> buffer `1..` -> parity.
    step_tap_names: Vec<String>,
    step_tap_fb: BTreeMap<(bool, u64), Vec<[PreparedLaunch; 2]>>,
    /// Step taps (`engine/insight/`): the readouts of the NIC-core features and the capture
    /// (must drop before `dev`).
    insight: Option<crate::engine::insight::Taps>,
    /// Activation steering (`--steer`): the projection's buffers, tile recipes and the running
    /// request's dose (must drop before `dev`).
    steer: Option<steer_rt::G4Steer>,
    live_weights: Option<crate::engine::gemma4_packer::live::Bank>,
    /// `--circuit-breaker`: the watcher of the single stream's request now running.
    breaker: Option<Arc<crate::circuit_breaker::Breaker>>,
    /// The engine's enqueue-ahead switch (`--k0-pipeline`), from load.
    step_k0_pipeline: bool,
    /// Tokens a sampled request produces before a step is queued behind another (`--k0-hold`).
    step_k0_hold: u64,
    /// `sample_check`: rows re-sampled on the host in the current request, and mismatches.
    samp_check_rows: u64,
    samp_check_bad: u64,
    embed_recipes: HashMap<u64, CompiledRecipe>,                   // T
    final_recipes: HashMap<u64, CompiledRecipe>,                   // T
    layer_recipes: HashMap<(G4LayerKind, u64, u64), CompiledRecipe>, // (kind, T, chunks; 0 sliding)
    /// Per layer: the pre-validated prefill launch of its current `(T, chunks)`.
    pf_prepared: Vec<Option<(u64, u64, PreparedLaunch)>>,
    /// Speculative decoding state (`--spec`): step recipes and the drafter (must drop before `dev`).
    specrt: Option<spec::G4SpecRt>,
    /// FP8 calibration load: running maxima of every layer's GEMM input sites.
    calib: Option<ActCalibrator>,
    /// Greedy requests use the drafter (off: they run the non-speculative step, for self-checks).
    spec_on: bool,

    // Reusable pinned host staging buffer (must drop before `dev`)
    stage_io: PinnedBuf,

    // HBM address maps (sub-allocated from sealed arenas owned by `dev`)
    weights_addr: BTreeMap<String, u64>,
    kv_addr: BTreeMap<String, (u64, u64)>,
    step_act_addr: BTreeMap<String, u64>,
    pf_scratch: BTreeMap<String, u64>,
    pf_x: [u64; 2],
    pf_ids: u64,
    pf_cursor: u64,
    pf_ple: u64,
    pf_hfin: u64,
    hbm_bytes: [u64; 5],
    live: Arc<LiveReporter>,

    // Image input (recipes and pinned memory: must drop before `dev`)
    vision: Option<vision::run::G4Vision>,
    vis_load: Option<units::VisLoad>,
    vis_recipes: HashMap<(units::VisRecipe, u64), CompiledRecipe>,
    /// Buffers of the tiles of a prefill unit beyond the first.
    pf_unit: Vec<units::TileBufs>,
    // Audio input (recipes and pinned memory: must drop before `dev`)
    audio: Option<audio::run::G4Audio>,
    /// Multi-lane batched decode state (`--parallel N`, must drop before `dev`).
    lanes: Option<lanes_rt::G4LaneRt>,

    // Device handle (dropped LAST)
    dev: HpuDevice,
}

/// Number of Gemma 4 lanes served for `cfg` given the verified gate (`g4l_lanes_allowed` +
/// `ln_served_lanes`).
pub(crate) fn served_lanes_count(
    cfg: &EngineConfig,
    drafter: crate::verified::G4LaneDrafter,
) -> u64 {
    let asked = cfg.lanes.max(1) as u64;
    let allowed = crate::verified::g4l_lanes_allowed(cfg.fp8_calibrate, drafter);
    crate::verified::ln_served_lanes(asked, crate::engine::MAX_LANES, allowed)
}

// SAFETY: `Gemma4Engine` exclusively owns its SynapseAI device context, streams, compiled recipes,
// pinned host buffers and launch descriptors; no handle is accessed concurrently, so moving
// ownership across threads (behind a `Mutex` in the server) is safe.
unsafe impl Send for Gemma4Engine {}

impl Gemma4Engine {
    pub(crate) fn switch_weights(&mut self, selection: &crate::weight_patch::Selection) -> Result<(), crate::weight_patch::LiveError> {
        let bank = self.live_weights.as_mut().ok_or_else(|| crate::weight_patch::LiveError::Rejected("start this model with --allow-runtime-patch".into()))?;
        bank.switch(selection, &self.dev, &mut self.stage_io)
    }

    /// Opens the card, validates the model, plans and seals device memory, uploads the weights.
    pub fn load(cfg: &EngineConfig) -> Result<Self, String> {
        Self::load_or_plan(cfg, None)?
            .ok_or_else(|| "internal error: the load produced no engine".to_string())
    }

    /// Fills the recipe cache for `cfg` and prints its device memory plan WITHOUT opening the
    /// card (graph compilation needs only an initialized SynapseAI): every recipe a load
    /// compiles, and the ones it compiles on first use (`recipes::build_further`), for the
    /// configuration and for `requests`. Safe to run while another process owns the card.
    pub fn build_cache(cfg: &EngineConfig, requests: &[crate::engine::BuildRequest]) -> Result<(), String> {
        if cfg.no_cache {
            return Err("--build-cache writes the recipe cache: drop --no-cache".into());
        }
        Self::load_or_plan(cfg, Some(requests)).map(|_| ())
    }

    /// `build`: the requests of a `--build-cache` run; stop after the recipes and the memory plan
    /// (`Ok(None)`), with no device.
    fn load_or_plan(
        cfg: &EngineConfig,
        build: Option<&[crate::engine::BuildRequest]>,
    ) -> Result<Option<Self>, String> {
        let t_start = Instant::now();
        let plan_only = build.is_some();
        let model_name = cfg
            .model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("gaudium-model")
            .to_string();

        let mut spec = ModelSpec::from_config_file(cfg.model_dir.join("config.json"))
            .map_err(|e| format!("load config.json: {e}"))?;
        spec.validate()
            .map_err(|e| format!("verified ModelSpec validation failed: {e}"))?;
        spec.gemma4
            .as_ref()
            .ok_or("Gemma4Engine: config.json is not a Gemma 4 model")?;
        // Weight precision. FP8 needs this model's own activation-scale table; it is read (and a
        // missing or foreign one refused) before the device is opened.
        // (`auto` with an explicitly named table means FP8 for this family: its checkpoints are
        // BF16, so a table is only ever named to run them in FP8.)
        let mut pcfg = cfg.clone();
        if cfg.precision == crate::engine::fp8_graph::WeightPrecision::Auto
            && cfg.fp8_act.is_some()
            && !cfg.fp8_calibrate
        {
            pcfg.precision = crate::engine::fp8_graph::WeightPrecision::Fp8;
        }
        let act = crate::engine::fp8_pack::resolve_precision(&pcfg, &mut spec)?;
        let fp8 = spec.fp8_weights;
        if !cfg.live_patches.is_empty() && (fp8 || cfg.fp8_calibrate) {
            return Err("--allow-runtime-patch requires BF16 Gemma 4 inference".into());
        }

        let mut spec_cfg = match &cfg.spec {
            Some(sc) => Some(spec::G4SpecCfg::open(sc)?),
            None => None,
        };

        let (max_pos, gen_eos) = read_model_limits(cfg);
        let max_ctx = align_up(cfg.max_ctx.max(G4_CHUNK), G4_CHUNK);
        if max_pos > 0 && max_ctx > max_pos {
            return Err(format!(
                "--max-ctx {max_ctx} exceeds the model's max_position_embeddings {max_pos}"
            ));
        }
        let max_chunks = max_ctx / G4_CHUNK;
        let mut eos_ids = spec.eos_token_ids.clone();
        for id in gen_eos {
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }

        // Configure kernel ELFs and the graph-compiler glue BEFORE SynapseAI is loaded.
        let kenv = KernelEnv::configure_from_dir(&cfg.kernels_dir)?;
        let elf_hashes = kenv.fingerprint_hashes(GEMMA4_ELFS)?;
        let samp_ready = crate::engine::sampler::vocab_supported(spec.vocab)
            && crate::engine::sampler::SAMPLER_ELFS
                .iter()
                .all(|e| kenv.present_elfs.contains_key(*e));
        let samp_elf_hashes = if samp_ready {
            let mut h = elf_hashes.clone();
            for (k, v) in kenv.fingerprint_hashes(crate::engine::sampler::SAMPLER_ELFS)? {
                if !h.iter().any(|(n, _)| *n == k) {
                    h.push((k, v));
                }
            }
            h
        } else {
            Vec::new()
        };
        if let Some(sc) = spec_cfg.as_mut() {
            // the speculative graphs alone carry the extra kernels: the fingerprints of the
            // non-speculative recipes are the same with and without a drafter
            sc.elf_hashes = elf_hashes.clone();
            let extra = sc.extra_elfs();
            sc.elf_hashes.extend(kenv.fingerprint_hashes(&extra)?);
        }
        if !kenv.gc_kernel_path.contains("libgaudium_ga.so") {
            return Err(format!(
                "the Gemma 4 glue library libgaudium_ga.so is missing from {}",
                cfg.kernels_dir.display()
            ));
        }

        let (api, driver_version) = graph_shared::load_synapse()?;
        // `--build-cache`: SynapseAI without a device. Declared before every compiled recipe so
        // recipes drop before the session closes.
        let _compile_session = graph_shared::compile_session(&api, plan_only)?;
        let dev_opt = graph_shared::open_device(&api, cfg, plan_only)?;
        let live = LiveReporter::for_device(dev_opt.as_ref(), &cfg.model_dir);
        let (free_hbm, total_hbm) = graph_shared::hbm_info(dev_opt.as_ref())?;

        let cache = graph_shared::recipe_cache(cfg, plan_only);

        // image input: the image path's share of the plan (none without `--vision-max-patches`,
        // a checkpoint without an image path, or a calibration load)
        let mut vis_geo = if spec.has_vision && !cfg.fp8_calibrate {
            vision::run::G4vGeo::plan(cfg)?
        } else {
            None
        };
        // audio input: the encoder's share of the plan (none without `--audio-max-tokens`, a
        // checkpoint without an encoder, or a calibration load). Its soft tokens land in the
        // image path's feature buffer, which makes room for them.
        let has_audio = spec.gemma4.as_ref().is_some_and(|g| g.has_audio);
        let aud_geo = if has_audio && !cfg.fp8_calibrate {
            audio::run::G4aGeo::plan(cfg)?
        } else {
            None
        };
        if let Some(a) = &aud_geo {
            // the encoder writes rows of the decoder's width into the feature buffer
            if a.d.dec_hid != spec.hidden {
                return Err(format!(
                    "the audio encoder writes rows of {} values; the decoder's are {}",
                    a.d.dec_hid, spec.hidden
                ));
            }
            let v = vis_geo.as_mut().ok_or(
                "audio input lands in the image path's feature buffer: load with --vision-max-patches > 0, or without audio (--audio-max-tokens 0)",
            )?;
            v.with_audio(a.budget.request_tokens, a.budget.pad_cols())?;
        }
        // the drafter must be one that runs beside the image path (the verified table): the
        // size's assistant reads the target's states and keys only, a block drafter embeds
        // prompt rows of its own
        let drafter_kind = spec_cfg
            .as_ref()
            .map(|s| if s.reads_prompt_rows() { "dflash2" } else { "mtp" });
        if vis_geo.is_some() && !crate::core::vision::drafter_runs_with_vision(drafter_kind, spec.family) {
            return Err("image input with a block drafter is not implemented: load without --vision-max-patches or with the size's own -assistant drafter".into());
        }

        let g4_drafter = match &spec_cfg {
            None => crate::verified::G4LaneDrafter::G4LdNone,
            Some(s) if s.reads_prompt_rows() => crate::verified::G4LaneDrafter::G4LdDFlash,
            Some(_) => crate::verified::G4LaneDrafter::G4LdAssist,
        };
        let served_lanes = served_lanes_count(cfg, g4_drafter);
        let n_lanes = served_lanes as usize;
        if cfg.lanes > 1 && n_lanes == 1 && cfg.verbose {
            eprintln!("[gaudium] gemma4: parallel lanes unavailable for this configuration; serving 1 lane");
        }
        // Multi-lane execution requires a batch-invariant norm, and FP8 weights require an FP8-safe
        // norm. Verified rule: `g4l_norm_allowed`.
        let norm = match std::env::var("GAUDIUM_G4_NORM") {
            Ok(v) if !v.is_empty() => {
                let m = G4NormMode::parse(&v)?;
                if !crate::verified::g4l_norm_allowed(
                    served_lanes,
                    fp8,
                    m.is_batch_invariant(),
                    m.is_fp8_safe(),
                ) {
                    let why = if fp8 {
                        "FP8 weights"
                    } else {
                        "parallel lanes (--parallel > 1)"
                    };
                    return Err(format!(
                        "GAUDIUM_G4_NORM={v} with {why}: this mode requires the row norm (a row's values must not depend on the row count of its pass)"
                    ));
                }
                m
            }
            // Default to Row norm across all Gemma 4 loads (p=1 and p>1, BF16 and FP8) so
            // default --parallel 1 and --parallel N decode steps are token-identical (AGENTS.md §7).
            // Explicit GAUDIUM_G4_NORM=tile|vendor remains available when `g4l_norm_allowed` permits.
            _ => G4NormMode::Row,
        };
        assert!(crate::verified::g4l_norm_allowed(
            served_lanes,
            fp8,
            norm.is_batch_invariant(),
            norm.is_fp8_safe(),
        ));

        // step taps: what the NIC-core features and the capture ask of this load (a plan without
        // a device plans the buffers as if the cores answered)
        let tap_model = ins_rt::tap_model(&G4Dims::from_spec(&spec, 1, norm)?);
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

        // ---- Plan + compile: find the largest prefill tile whose exact post-compile plan fits ----
        let mut tile = cfg.prefill_tile.clamp(1, G4_MAX_PREFILL_TILE);
        let mut fixed_ws_floor = MIN_SHARED_WORKSPACE_BYTES;
        let (
            dims,
            plan,
            vis_load,
            prefill_tile,
            mut head,
            mut step1,
            mut pre_layers,
            specrt,
            mut vision,
            mut pre_vis,
            mut audio,
            lane_plan,
            ws_bytes,
            weights_bytes,
            kv_bytes,
            ring_bytes,
            act_bytes,
            planned_total,
        ) = 'tile_fit: loop {
            let (dims, plan, vis_load, lane_specs) = loop {
                // a sliding layer's ring holds its window beside the widest pass (tile or verify)
                let pass_rows = tile.max(spec_cfg.as_ref().map_or(1, |s| s.max_rows()));
                let mut d = G4Dims::from_spec(&spec, pass_rows, norm)?;
                // step taps: the batched steps keep the tensors a feature reads in buffers of
                // their own (without taps their graphs are unchanged)
                if n_lanes > 1 {
                    d.tap_keep = tap_want.as_ref().map_or_else(Vec::new, |w| w.tensors.clone());
                }
                // steering: the projection after the patch's layer, or why this load has none
                d.steer = steer_rt::at_load(tap_want.as_ref(), &d, &kenv, cfg.fp8_calibrate)?;
                if let Some(sc) = spec_cfg.as_mut() {
                    sc.tile = tile;
                    sc.check_target(&d)?;
                }
                let vl = match &vis_geo {
                    Some(g) => Some(units::VisLoad::new(g.clone(), &spec, &d, tile)?),
                    None => None,
                };
                let mut p = G4Plan::build(
                    &d,
                    max_ctx,
                    max_chunks,
                    tile,
                    spec_cfg.as_ref(),
                    vl.as_ref(),
                    aud_geo.as_ref(),
                );
                // step taps: the tapped tensors' further buffers and the radar's summaries, each
                // with the room to lie in one address window of the NIC cores
                if let Some(w) = &tap_want {
                    p.tap_lens = crate::engine::insight::plan(w, &tap_model, &mut p.step_acts, true)?;
                }
                let ls = if n_lanes > 1 {
                    let mut ls = lanes_rt::G4LaneSpecs::build(
                        n_lanes,
                        &d,
                        spec_cfg.as_ref(),
                        &kenv,
                        &elf_hashes,
                        max_ctx,
                        max_chunks,
                    )?;
                    if let Some(w) = &tap_want {
                        ls.add_tap_buffers(w)?;
                    }
                    Some(ls)
                } else {
                    None
                };
                let (fits, total, est_acts) = if n_lanes > 1 {
                    let ls_ref = ls.as_ref().expect("lane_specs");
                    let single_act_base = p.act_bytes_without_sp(&ls_ref.sp_lane_specs);
                    let planned = lanes_rt::plan_multilane_bytes(
                        &d,
                        n_lanes,
                        &p.kv,
                        &p.rings,
                        Some(ls_ref),
                        p.weights_bytes(),
                        single_act_base,
                        fixed_ws_floor,
                    )?;
                    // `--build-cache`: the widest tile (a load that finds it does not fit settles
                    // on a narrower one and compiles that width's recipes on the card)
                    let res = match &dev_opt {
                        Some(_) => lanes_rt::check_multilane_fit(
                            &d,
                            n_lanes,
                            &p.kv,
                            &p.rings,
                            Some(ls_ref),
                            p.weights_bytes(),
                            single_act_base,
                            fixed_ws_floor,
                            free_hbm,
                            HBM_HEADROOM_BYTES,
                        )
                        .map(|_| ()),
                        None => Ok(()),
                    };
                    (res, planned.total, planned.act_bytes)
                } else {
                    let planned = p.total(fixed_ws_floor);
                    let res = match &dev_opt {
                        Some(dev) => dev
                            .check_plan_fits(planned, HBM_HEADROOM_BYTES)
                            .map(|_| ())
                            .map_err(|e| format!("{e}")),
                        None => Ok(()),
                    };
                    (res, planned, p.act_bytes())
                };
                match fits {
                    Ok(()) => break (d, p, vl, ls),
                    Err(e) if tile <= G4_MIN_PREFILL_TILE => {
                        if n_lanes > 1 {
                            return Err(e);
                        }
                        return Err(format!(
                            "HBM plan does not fit at max_ctx={max_ctx} even with a {tile}-row prefill tile: planned {:.2} GiB (weights {:.2}, global KV {:.2}, rings {:.2}, activations {:.2}, workspace {:.2}{}) of {:.2} GiB free: {e}",
                            gib(total),
                            gib(p.weights_bytes()),
                            gib(p.kv_bytes()),
                            gib(p.ring_bytes()),
                            gib(est_acts),
                            gib(fixed_ws_floor),
                            p.aud.as_ref().map_or(String::new(), |a| format!(
                                "; the audio encoder's {:.2} GiB of weights and {:.2} GiB of buffers are in these, --audio-max-tokens 0 frees them",
                                gib(a.weights_bytes()),
                                gib(a.act_bytes())
                            )),
                            gib(free_hbm),
                        ));
                    }
                    Err(_) => {
                        let next_tile = (tile / 2).max(G4_MIN_PREFILL_TILE);
                        if cfg.verbose {
                            eprintln!(
                                "[gaudium] gemma4: plan with a {tile}-row prefill tile needs {:.2} GiB (activations {:.2} GiB); trying {next_tile}",
                                gib(total),
                                gib(est_acts),
                            );
                        }
                        tile = next_tile;
                    }
                }
            };
            let prefill_tile = tile;

            if cfg.verbose {
                eprintln!(
                    "[gaudium] device=Gaudi2 driver={} HBM={:.2}/{:.2} GiB family=Gemma4 weights={} layers={} (global={}, sliding={}, without keys={}) hidden={} heads={}q s={}x{} g={}x{} keqv={} ple={} window={} ring={} norm={:?} max_ctx={} ({} chunks) tile={}",
                    driver_version,
                    gib(free_hbm),
                    gib(total_hbm),
                    if dims.fp8 { "FP8" } else { "BF16" },
                    dims.n_layers,
                    (0..dims.n_layers).filter(|&l| dims.is_global(l)).count(),
                    (0..dims.n_layers).filter(|&l| !dims.is_global(l)).count(),
                    dims.n_layers - dims.first_shared,
                    dims.hid,
                    dims.nh,
                    dims.s_nkv,
                    dims.s_dh,
                    dims.g_nkv,
                    dims.g_dh,
                    dims.keqv,
                    dims.ple,
                    dims.window,
                    dims.ring,
                    dims.norm,
                    max_ctx,
                    max_chunks,
                    prefill_tile,
                );
                if let Some(sc) = &spec_cfg {
                    eprintln!("[gaudium] {}", sc.describe(&dims));
                }
            }

            // ---- Compile the recipes every request needs, before any device allocation ----
            let t_comp = Instant::now();
            let note = |r: &CompiledRecipe| {
                if cfg.verbose {
                    eprintln!(
                        "[gaudium] recipe {} cache_hit={} ws={:.2} MiB",
                        r.name,
                        r.from_cache,
                        mib(r.ws_size)
                    );
                }
            };
            let head = build_head_graph(&dims, &elf_hashes)
                .compile(Arc::clone(&api), &cache, &driver_version)
                .map_err(|e| format!("compile head: {e}"))?;
            note(&head);
            let step1 = build_step_graph(&dims, max_ctx, 1, &elf_hashes)
                .compile(Arc::clone(&api), &cache, &driver_version)
                .map_err(|e| format!("compile decode step (1 chunk): {e}"))?;
            note(&step1);
            let mut max_ws = head.ws_size.max(step1.ws_size);
            let mut tile_indep_ws = head.ws_size;
            // FP8 graphs compile with the persistent-output reuse off, so their intermediates live in
            // the workspace: compile the widest prefill recipes now, before the workspace is sized.
            let mut pre_layers: Vec<((G4LayerKind, u64, u64), CompiledRecipe)> = Vec::new();
            if dims.fp8 {
                for kind in dims.kinds() {
                    let mut chunk_counts = vec![1u64];
                    if kind.is_global() && max_chunks > 1 {
                        chunk_counts.push(max_chunks);
                    }
                    for nch in chunk_counts {
                        let r = build_layer_graph(&dims, kind, prefill_tile, max_ctx, nch, &elf_hashes)
                            .compile(Arc::clone(&api), &cache, &driver_version)
                            .map_err(|e| format!("compile prefill layer {kind:?}: {e}"))?;
                        note(&r);
                        max_ws = max_ws.max(r.ws_size);
                        pre_layers.push((recipes::layer_key(kind, prefill_tile, nch), r));
                    }
                }
            }
            let specrt = match &spec_cfg {
                Some(sc) => {
                    let rt = spec::G4SpecRt::prepare(
                        sc.clone(),
                        &dims,
                        max_ctx,
                        max_chunks,
                        &api,
                        &cache,
                        &driver_version,
                        cfg.verbose,
                    )?;
                    max_ws = max_ws.max(rt.max_ws());
                    Some(rt)
                }
                None => None,
            };
            // image input: the image path's largest recipes and the decoder's image-tile recipes at
            // the planned tile, so the shared workspace covers them
            let mut vision = vis_load
                .as_ref()
                .map(|vl| -> Result<vision::run::G4Vision, String> {
                    let elf = kenv.fingerprint_hashes(vision::graphs::G4V_ELFS)?;
                    Ok(vision::run::G4Vision::new(vl.geo.clone(), elf))
                })
                .transpose()?;
            let mut pre_vis: Vec<((units::VisRecipe, u64), CompiledRecipe)> = Vec::new();
            if let (Some(v), Some(vl)) = (vision.as_mut(), vis_load.as_ref()) {
                let vis_tower_ws = v.compile_planned(&api, &cache, &driver_version)?;
                max_ws = max_ws.max(vis_tower_ws);
                tile_indep_ws = tile_indep_ws.max(vis_tower_ws);
                let mut elf = elf_hashes.clone();
                elf.extend_from_slice(v.elf());
                let mut gbs = vec![(
                    units::VisRecipe::Embed,
                    vision::graphs::build_embed_vis_graph(&dims, vl.geo.feat_cols, prefill_tile, &elf),
                )];
                if vl.bidir {
                    for (kind, kv) in [
                        (units::VisRecipe::SlidingExt, false),
                        (units::VisRecipe::SlidingKv, true),
                    ] {
                        gbs.push((kind, build_sliding_vis_graph(&dims, prefill_tile, max_ctx, kv, &elf)));
                    }
                }
                for (kind, gb) in gbs {
                    let r = gb
                        .compile(Arc::clone(&api), &cache, &driver_version)
                        .map_err(|e| format!("compile vision {kind:?}: {e}"))?;
                    note(&r);
                    max_ws = max_ws.max(r.ws_size);
                    pre_vis.push(((kind, prefill_tile), r));
                }
                if cfg.verbose {
                    eprintln!(
                        "[gaudium] gemma4 vision: {:?} path, images of up to {} soft tokens, {} per request, feature buffer {} columns, two-way blocks {} (units of up to {} tiles), {:.2} GiB weights + {:.2} GiB buffers",
                        vl.geo.d.kind,
                        vision::soft_budget(&vl.geo.spec),
                        vl.geo.max_tokens,
                        vl.geo.feat_cols,
                        vl.bidir,
                        vl.unit_tiles,
                        gib(plan.vis.as_ref().map_or(0, |p| p.weights_bytes())),
                        gib(plan.vis.as_ref().map_or(0, |p| p.act_bytes())),
                    );
                }
            }
            // audio input: the encoder's recipes for the longest clip, so the workspace covers them
            let mut audio = aud_geo
                .as_ref()
                .map(|g| -> Result<audio::run::G4Audio, String> {
                    let elf = kenv.fingerprint_hashes(audio::graphs::G4A_ELFS)?;
                    Ok(audio::run::G4Audio::new(g.clone(), elf))
                })
                .transpose()?;
            if let Some(a) = audio.as_mut() {
                let aud_ws = a.compile_planned(&api, &cache, &driver_version)?;
                max_ws = max_ws.max(aud_ws);
                tile_indep_ws = tile_indep_ws.max(aud_ws);
                if cfg.verbose {
                    eprintln!(
                        "[gaudium] gemma4 audio: clips of up to {} soft tokens, {} per request, recipes of up to {} rows, {:.2} GiB weights + {:.2} GiB buffers",
                        a.geo.budget.clip_tokens,
                        a.geo.budget.request_tokens,
                        a.geo.budget.max_rows,
                        gib(plan.aud.as_ref().map_or(0, |p| p.weights_bytes())),
                        gib(plan.aud.as_ref().map_or(0, |p| p.act_bytes())),
                    );
                }
            }
            if cfg.verbose {
                eprintln!(
                    "[gaudium] core recipes ready in {:.2}s (max_ws={:.2} MiB)",
                    t_comp.elapsed().as_secs_f64(),
                    mib(max_ws)
                );
            }

            let lane_plan = if let Some(ls) = lane_specs {
                let lp = lanes_rt::G4LanePlan::prepare(
                    ls,
                    &dims,
                    specrt.as_ref().map(|rt| rt.cfg()),
                    max_ctx,
                    max_chunks,
                    &api,
                    &cache,
                    &driver_version,
                    cfg.verbose,
                    true,
                    false,
                )?;
                max_ws = max_ws.max(lp.max_ws);
                Some(lp)
            } else {
                None
            };

            // ---- Exact arena sizes and post-compile fit check (retry smaller tile if needed) ----
            let ws_bytes = align_up(max_ws.max(MIN_SHARED_WORKSPACE_BYTES), 256);
            let weights_bytes = plan.weights_bytes();
            let single_act_bytes = plan.act_bytes();
            let (kv_bytes, ring_bytes, act_bytes, planned_total) = if n_lanes > 1 {
                let lp = lane_plan.as_ref().expect("lane_plan");
                let single_act_base = plan.act_bytes_without_sp(&lp.specs.sp_lane_specs);
                let ml = if dev_opt.is_some() {
                    match lanes_rt::check_multilane_fit(
                        &dims,
                        n_lanes,
                        &plan.kv,
                        &plan.rings,
                        Some(&lp.specs),
                        weights_bytes,
                        single_act_base,
                        ws_bytes,
                        free_hbm,
                        HBM_HEADROOM_BYTES,
                    ) {
                        Ok(ml) => ml,
                        Err(_) if prefill_tile > G4_MIN_PREFILL_TILE => {
                            let next_tile = (prefill_tile / 2).max(G4_MIN_PREFILL_TILE);
                            if cfg.verbose {
                                eprintln!(
                                    "[gaudium] gemma4: compiled recipes require {:.2} MiB workspace and overflow HBM with {prefill_tile}-row prefill tile; retrying {next_tile}",
                                    mib(ws_bytes),
                                );
                            }
                            fixed_ws_floor = fixed_ws_floor.max(align_up(tile_indep_ws, 256));
                            tile = next_tile;
                            continue 'tile_fit;
                        }
                        Err(e) => return Err(e),
                    }
                } else {
                    lanes_rt::plan_multilane_bytes(
                        &dims,
                        n_lanes,
                        &plan.kv,
                        &plan.rings,
                        Some(&lp.specs),
                        weights_bytes,
                        single_act_base,
                        ws_bytes,
                    )?
                };
                (ml.kv_bytes, ml.ring_bytes, ml.act_bytes, ml.total)
            } else {
                let kv_bytes = plan.kv_bytes();
                let ring_bytes = plan.ring_bytes();
                let act_bytes = single_act_bytes;
                let planned_total = plan.total(ws_bytes);
                if let Some(dev) = &dev_opt {
                    if let Err(e) = dev.check_plan_fits(planned_total, HBM_HEADROOM_BYTES) {
                        if prefill_tile > G4_MIN_PREFILL_TILE {
                            let next_tile = (prefill_tile / 2).max(G4_MIN_PREFILL_TILE);
                            if cfg.verbose {
                                eprintln!(
                                    "[gaudium] gemma4: compiled recipes require {:.2} MiB workspace and overflow HBM with {prefill_tile}-row prefill tile; retrying {next_tile}",
                                    mib(ws_bytes),
                                );
                            }
                            fixed_ws_floor = fixed_ws_floor.max(align_up(tile_indep_ws, 256));
                            tile = next_tile;
                            continue 'tile_fit;
                        }
                        return Err(format!("HBM plan check failed: {e}"));
                    }
                }
                (kv_bytes, ring_bytes, act_bytes, planned_total)
            };
            break 'tile_fit (
                dims,
                plan,
                vis_load,
                prefill_tile,
                head,
                step1,
                pre_layers,
                specrt,
                vision,
                pre_vis,
                audio,
                lane_plan,
                ws_bytes,
                weights_bytes,
                kv_bytes,
                ring_bytes,
                act_bytes,
                planned_total,
            );
        };
        let mem_report = plan.mem_report_with_lanes(
            ws_bytes,
            specrt.is_some(),
            &model_name,
            &dims,
            max_ctx,
            prefill_tile,
            specrt.as_ref().map(|rt| rt.cfg().method_name()),
            vis_load.as_ref().map(|vl| &vl.geo),
            aud_geo.as_ref(),
            n_lanes,
            lane_plan.as_ref(),
        );
        let mem_report_ok = mem_report.matches_plan(planned_total);
        let Some(mut dev) = dev_opt else {
            // `--build-cache`: the plan, and the recipes a load compiles on first use
            eprintln!(
                "[gaudium] build-cache: HBM plan {:.2} GiB with {n_lanes} lane(s) and a {prefill_tile}-row prefill tile (weights {:.2}, global KV {:.2}, rings {:.2}, activations {:.2}, workspace {:.2}); the card is not opened, so its free memory is unknown",
                gib(planned_total),
                gib(weights_bytes),
                gib(kv_bytes),
                gib(ring_bytes),
                gib(act_bytes),
                gib(ws_bytes),
            );
            if mem_report_ok {
                mem_report.log_plan();
            }
            recipes::build_further(
                &recipes::BuildCtx {
                    api: &api,
                    cache: &cache,
                    driver: &driver_version,
                    dims: &dims,
                    max_ctx,
                    max_chunks,
                    tile: prefill_tile,
                    elf: &elf_hashes,
                    samp_elf: samp_ready.then_some(samp_elf_hashes.as_slice()),
                    vision: vision.as_ref().zip(vis_load.as_ref()),
                    specrt: specrt.as_ref(),
                    lane_plan: lane_plan.as_ref(),
                    spec_cfg: specrt.as_ref().map(|rt| rt.cfg()),
                    ws_bytes,
                    verbose: cfg.verbose,
                },
                build.unwrap_or(&[]),
            )?;
            eprintln!(
                "[gaudium] build-cache: done in {:.1}s",
                t_start.elapsed().as_secs_f64()
            );
            return Ok(None);
        };
        if cfg.verbose && mem_report_ok {
            mem_report.log_plan();
        }
        // Fit checks already ran inside `'tile_fit`; retain device-level sanity check before alloc.
        dev.check_plan_fits(planned_total, HBM_HEADROOM_BYTES)
            .map_err(|e| format!("HBM plan check failed: {e}"))?;
        if cfg.verbose {
            eprintln!(
                "[gaudium] HBM plan fits ({n_lanes} lane(s)): total={:.2} GiB of {:.2} GiB free | weights={:.2} GiB, global_kv={:.2} GiB, rings={:.2} GiB, acts={:.2} GiB (step {:.1} MiB, prefill scratch {:.1} MiB), ws={:.2} MiB",
                gib(planned_total),
                gib(free_hbm),
                gib(weights_bytes),
                gib(kv_bytes),
                gib(ring_bytes),
                gib(act_bytes),
                mib(G4Plan::sum(&plan.step_acts)),
                mib(G4Plan::sum(&plan.pf_scratch)),
                mib(ws_bytes),
            );
        }

        let mut weights_arena = dev
            .alloc_arena(weights_bytes, HbmCat::CatWeights, "g4_weights_arena")
            .map_err(|e| format!("alloc weights arena: {e}"))?;
        let mut kv_arena = dev
            .alloc_arena(kv_bytes, HbmCat::CatKv, "g4_global_kv_arena")
            .map_err(|e| format!("alloc global KV arena: {e}"))?;
        let mut ring_arena = if ring_bytes > 0 {
            Some(
                dev.alloc_arena(ring_bytes, HbmCat::CatKv, "g4_ring_arena")
                    .map_err(|e| format!("alloc ring arena: {e}"))?,
            )
        } else {
            None
        };
        let mut act_arena = dev
            .alloc_arena(act_bytes, HbmCat::CatScratch, "g4_act_arena")
            .map_err(|e| format!("alloc act arena: {e}"))?;

        let mut weights_addr = BTreeMap::new();
        for (name, &bytes) in &plan.weights {
            weights_addr.insert(name.clone(), arena_take(&mut weights_arena, bytes)?);
        }
        let mut kv_addr = BTreeMap::new();
        for (name, &bytes) in &plan.kv {
            kv_addr.insert(name.clone(), (arena_take(&mut kv_arena, bytes)?, bytes));
        }
        if let Some(arena) = ring_arena.as_mut() {
            for (name, &bytes) in &plan.rings {
                kv_addr.insert(name.clone(), (arena_take(arena, bytes)?, bytes));
            }
        }
        let mut step_act_addr = BTreeMap::new();
        for (name, &bytes) in &plan.step_acts {
            step_act_addr.insert(name.clone(), arena_take(&mut act_arena, bytes)?);
        }
        // step taps: each buffer a core reads is placed in its room, in one window
        crate::engine::insight::place(&plan.tap_lens, &mut step_act_addr)?;
        let mut pf_scratch = BTreeMap::new();
        for (name, &bytes) in &plan.pf_scratch {
            pf_scratch.insert(name.clone(), arena_take(&mut act_arena, bytes)?);
        }
        let pf_x = [
            arena_take(&mut act_arena, plan.pf_x_bytes)?,
            arena_take(&mut act_arena, plan.pf_x_bytes)?,
        ];
        let pf_ids = arena_take(&mut act_arena, plan.pf_ids_bytes)?;
        let pf_cursor = arena_take(&mut act_arena, PF_CURSOR_BYTES)?;
        let pf_ple = arena_take(&mut act_arena, plan.pf_ple_bytes)?;
        let pf_hfin = arena_take(&mut act_arena, plan.pf_hfin_bytes)?;
        // image input: the image path's weights and buffers, the unit tiles' buffers
        let mut vis_w_addr = BTreeMap::new();
        let mut vis_act_addr = BTreeMap::new();
        let mut vis_x = [0u64; 2];
        if let Some(vp) = plan.vis.as_ref() {
            for (name, &bytes) in &vp.weights {
                vis_w_addr.insert(name.clone(), arena_take(&mut weights_arena, bytes)?);
            }
            for (name, &bytes) in &vp.acts {
                vis_act_addr.insert(name.clone(), arena_take(&mut act_arena, bytes)?);
            }
            if vp.x_bytes > 0 {
                vis_x = [
                    arena_take(&mut act_arena, vp.x_bytes)?,
                    arena_take(&mut act_arena, vp.x_bytes)?,
                ];
            }
        }
        // audio input: the encoder's weights and buffers
        let mut aud_w_addr = BTreeMap::new();
        let mut aud_act_addr = BTreeMap::new();
        let mut aud_x = [0u64; 2];
        if let Some(ap) = plan.aud.as_ref() {
            for (name, &bytes) in &ap.weights {
                aud_w_addr.insert(name.clone(), arena_take(&mut weights_arena, bytes)?);
            }
            for (name, &bytes) in &ap.acts {
                aud_act_addr.insert(name.clone(), arena_take(&mut act_arena, bytes)?);
            }
            aud_x = [
                arena_take(&mut act_arena, ap.x_bytes)?,
                arena_take(&mut act_arena, ap.x_bytes)?,
            ];
        }
        let mut pf_unit = Vec::new();
        for _ in 0..plan.unit_extra {
            pf_unit.push(units::TileBufs {
                x: [
                    arena_take(&mut act_arena, plan.pf_x_bytes)?,
                    arena_take(&mut act_arena, plan.pf_x_bytes)?,
                ],
                ids: arena_take(&mut act_arena, plan.pf_ids_bytes)?,
                cursor: arena_take(&mut act_arena, PF_CURSOR_BYTES)?,
                ext: arena_take(&mut act_arena, plan.pf_ids_bytes)?,
            });
        }

        let lane_rt = match lane_plan {
            Some(lp) => Some(lanes_rt::G4LaneRt::new(
                lp,
                &plan.kv,
                &plan.rings,
                dims.n_layers,
                &mut |b| arena_take(&mut kv_arena, b),
                &mut |b| match ring_arena.as_mut() {
                    Some(a) => arena_take(a, b),
                    None => Err("no ring arena allocated".into()),
                },
                &mut |b| arena_take(&mut act_arena, b),
            )?),
            None => None,
        };

        dev.seal_with_shared_workspace(ws_bytes)
            .map_err(|e| format!("seal HBM allocations: {e}"))?;

        let hbm_bytes = [weights_bytes, kv_bytes, ring_bytes, act_bytes, ws_bytes];
        if mem_report_ok {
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

        head.bind_shared_workspace(&dev)
            .map_err(|e| format!("bind head ws: {e}"))?;
        step1
            .bind_shared_workspace(&dev)
            .map_err(|e| format!("bind step ws: {e}"))?;
        for (_, r) in pre_layers.iter_mut() {
            r.bind_shared_workspace(&dev)
                .map_err(|e| format!("bind {} ws: {e}", r.name))?;
        }
        for (_, r) in pre_vis.iter_mut() {
            r.bind_shared_workspace(&dev)
                .map_err(|e| format!("bind {} ws: {e}", r.name))?;
        }
        if let Some(v) = vision.as_mut() {
            v.bind_workspaces(&dev)?;
        }
        if let Some(a) = audio.as_mut() {
            a.bind_workspaces(&dev)?;
        }

        // ---- Upload weights and RoPE tables from the mmap'd checkpoint ----
        let t_up = Instant::now();
        let store =
            SafetensorsStore::open(&cfg.model_dir).map_err(|e| format!("open safetensors: {e}"))?;
        let packer = Gemma4Packer::new(&store, &spec, &dims);
        let live_weights = crate::engine::gemma4_packer::live::Bank::prepare(
            &packer, cfg, &plan.weights, &weights_addr, &weights_arena,
        )?;
        let images = cfg.weight_patch.as_ref().map(|p| packer.prepare(p, &plan.weights)
            .map_err(|e| format!("--weight-patch '{}': {e}", p.name))).transpose()?;
        let packer = match &images {
            Some(m) => {
                for name in m.keys() {
                    crate::engine::gemma4_packer::validate_destination(&weights_arena, weights_addr[name], plan.weights[name])?;
                }
                packer.with_images(m)
            }
            None => packer,
        };
        let fpacker = G4Fp8Packer::new(
            &packer,
            &dims,
            act,
            crate::engine::fp8_pack::cache_dir_of(cfg),
        );
        let mut stage_upload = dev
            .alloc_pinned(STAGE_BUF_BYTES)
            .map_err(|e| format!("alloc pinned upload stage: {e}"))?;

        let mut uploaded_bytes = 0u64;
        for (c_name, s_name, glob) in [("rope_c", "rope_s", true), ("rope_sc", "rope_ss", false)] {
            if !weights_addr.contains_key(c_name) {
                continue;
            }
            let (c, s) = if glob {
                packer.global_rope_tables(max_ctx as usize)
            } else {
                packer.sliding_rope_tables(max_ctx as usize)
            };
            for (name, data) in [(c_name, &c), (s_name, &s)] {
                if data.len() as u64 != plan.weights[name] {
                    return Err(format!(
                        "RoPE table '{name}' has {} bytes, the graph tensor {}",
                        data.len(),
                        plan.weights[name]
                    ));
                }
                dev.upload_h2d_chunked(data, weights_addr[name], &mut stage_upload)
                    .map_err(|e| format!("upload {name}: {e}"))?;
                uploaded_bytes += data.len() as u64;
            }
        }
        for (name, &addr) in &weights_addr {
            if name.starts_with("rope_") {
                continue;
            }
            let expected = plan.weights[name];
            let data: std::borrow::Cow<'_, [u8]> = if spec::is_spec_weight(name) {
                let rt = specrt
                    .as_ref()
                    .ok_or_else(|| format!("tensor '{name}' without a speculative runtime"))?;
                std::borrow::Cow::Owned(rt.pack_weight(name, expected)?)
            } else if name == steer_rt::STEER_R {
                let st = tap_want.as_ref().and_then(|w| w.steer.as_ref()).ok_or("a steering direction without a patch")?;
                std::borrow::Cow::Owned(steer_rt::direction_bytes(&st.patch.layers[st.patch.trigger].dir.direction))
            } else {
                fpacker.pack(name)?
            };
            if data.len() as u64 != expected {
                return Err(format!(
                    "weight '{name}' packed size {} != graph tensor size {expected}",
                    data.len()
                ));
            }
            dev.upload_h2d_chunked(&data, addr, &mut stage_upload)
                .map_err(|e| format!("upload weight '{name}': {e}"))?;
            uploaded_bytes += expected;
        }
        if let Some(v) = vision.as_mut() {
            for (name, &addr) in &vis_w_addr {
                let data = vision::run::pack_weight(&store, &v.geo, name)?;
                let expected = plan.vis.as_ref().map_or(0, |p| p.weights[name]);
                if data.len() as u64 != expected {
                    return Err(format!(
                        "vision weight '{name}' packed size {} != graph tensor size {expected}",
                        data.len()
                    ));
                }
                dev.upload_h2d_chunked(&data, addr, &mut stage_upload)
                    .map_err(|e| format!("upload vision weight '{name}': {e}"))?;
                uploaded_bytes += expected;
            }
            let feat = *pf_scratch
                .get("vis_feat")
                .ok_or("the plan has no feature buffer")?;
            v.attach(&store, &dev, vis_w_addr, vis_act_addr, vis_x, feat)?;
            if let Some(a) = audio.as_mut() {
                for (name, &addr) in &aud_w_addr {
                    let data = audio::run::pack_weight(&store, &a.geo.d, name)?;
                    let expected = plan.aud.as_ref().map_or(0, |p| p.weights[name]);
                    if data.len() as u64 != expected {
                        return Err(format!(
                            "audio weight '{name}' packed size {} != graph tensor size {expected}",
                            data.len()
                        ));
                    }
                    dev.upload_h2d_chunked(&data, addr, &mut stage_upload)
                        .map_err(|e| format!("upload audio weight '{name}': {e}"))?;
                    uploaded_bytes += expected;
                }
                a.attach(&dev, aud_w_addr, aud_act_addr, aud_x, feat, v.geo.feat_cols)?;
            }
        }
        let fstats = fpacker.stats();
        drop(fpacker);
        drop(images);
        drop(store);
        if cfg.verbose {
            let dt = t_up.elapsed().as_secs_f64();
            eprintln!(
                "[gaudium] uploaded {:.2} GiB weights in {:.2}s ({:.2} GiB/s)",
                gib(uploaded_bytes),
                dt,
                gib(uploaded_bytes) / dt.max(1e-6),
            );
            if fstats.matrices > 0 {
                eprintln!(
                    "[gaudium] FP8 weights: {} matrices ({:.2} G codes, {} from the cache), {:.1} s of host quantisation / cache reads",
                    fstats.matrices,
                    fstats.codes as f64 / 1e9,
                    fstats.from_cache,
                    fstats.seconds
                );
            }
        }

        // ---- Zero the K / V state once: a masked key must be a finite number ----
        // (a masked slot's probability is exactly 0, and 0 x finite = 0 in the P . V GEMM; a
        // request never reads a slot it has not written, so no per-request clear is needed.)
        stage_upload.as_mut_slice().fill(0);
        let stage_zero = stage_upload;
        let t_zero = Instant::now();
        for &(addr, bytes) in kv_addr.values() {
            dev.zero_hbm_chunked(addr, bytes, &stage_zero)
                .map_err(|e| format!("zero K/V state: {e}"))?;
        }
        // The first DFlash block uses the single-request graph even with multiple lanes.
        // TODO(rusty-bends-overhaul): zero each block's planned extent before its first partial write.
        for (name, &bytes) in &plan.step_acts {
            if spec::dflash::is_block_cache(name) {
                dev.zero_hbm_chunked(step_act_addr[name], bytes, &stage_zero)
                    .map_err(|e| format!("zero drafter block cache {name}: {e}"))?;
            }
        }
        if let Some(rt) = lane_rt.as_ref() {
            rt.zero_inactive(&dev, &stage_zero)?;
        }
        if cfg.verbose {
            eprintln!(
                "[gaudium] zeroed {:.2} GiB of K/V state in {:.2}s; total init {:.2}s",
                gib(kv_bytes + ring_bytes),
                t_zero.elapsed().as_secs_f64(),
                t_start.elapsed().as_secs_f64()
            );
        }

        drop(stage_zero);

        let stage_io_bytes = ((spec.vocab as usize) * 2)
            .max((prefill_tile as usize) * 4)
            .max(n_lanes * 128)
            .max(4096);
        let stage_io = dev
            .alloc_pinned(stage_io_bytes)
            .map_err(|e| format!("alloc pinned io stage: {e}"))?;

        let n_layers = dims.n_layers;
        let mut engine = Self {
            spec,
            dims,
            max_ctx,
            max_chunks,
            prefill_tile,
            eos_ids,
            verbose: cfg.verbose,
            driver_version,
            cache,
            elf_hashes,
            samp_ready,
            samp_elf_hashes,
            head,
            head_samp: None,
            step_recipes: BTreeMap::new(),
            step_samp_recipes: BTreeMap::new(),
            step_fb: BTreeMap::new(),
            step_samp_fb: BTreeMap::new(),
            step_tap_names: tap_want.as_ref().map_or_else(Vec::new, |w| w.tensors.clone()),
            step_tap_fb: BTreeMap::new(),
            insight: None,
            steer: None,
            live_weights,
            breaker: None,
            step_k0_pipeline: cfg.step.k0_pipeline,
            step_k0_hold: cfg.step.k0_hold,
            samp_check_rows: 0,
            samp_check_bad: 0,
            embed_recipes: HashMap::new(),
            final_recipes: HashMap::new(),
            layer_recipes: pre_layers.into_iter().collect(),
            pf_prepared: (0..n_layers).map(|_| None).collect(),
            specrt,
            calib: cfg.fp8_calibrate.then(ActCalibrator::new),
            spec_on: true,
            stage_io,
            weights_addr,
            kv_addr,
            step_act_addr,
            pf_scratch,
            pf_x,
            pf_ids,
            pf_cursor,
            pf_ple,
            pf_hfin,
            hbm_bytes,
            live,
            vision,
            vis_load,
            vis_recipes: pre_vis.into_iter().collect(),
            pf_unit,
            audio,
            lanes: None,
            dev,
        };
        engine.step_fb.insert(
            1,
            [
                engine.prepare_step_parity(&step1, 0)?,
                engine.prepare_step_parity(&step1, 1)?,
            ],
        );
        let taps = engine.prepare_step_taps(&step1)?;
        if !taps.is_empty() {
            engine.step_tap_fb.insert((false, 1), taps);
        }
        engine.step_recipes.insert(1, step1);
        if engine.samp_ready {
            let rsel = *engine
                .step_act_addr
                .get(crate::engine::sampler::SAMP_RSEL)
                .ok_or("missing step 'samp_rsel'")?;
            engine.write_i32_scalar(rsel, 0)?;
        }
        spec::finish(&mut engine)?;
        if let Some(mut rt) = lane_rt {
            rt.finish(&engine.dev, &engine.weights_addr, &engine.step_act_addr)?;
            engine.lanes = Some(rt);
        }
        if let (Some(at), Some(st)) = (engine.dims.steer.clone(), tap_want.as_ref().and_then(|w| w.steer.clone())) {
            let addr = |m: &BTreeMap<String, u64>, n: &str| m.get(n).copied().ok_or_else(|| format!("the steering buffer '{n}' was not planned"));
            let (dose, x, r) = (addr(&engine.step_act_addr, steer_rt::STEER_DOSE)?, addr(&engine.pf_scratch, steer_rt::STEER_X)?, addr(&engine.weights_addr, steer_rt::STEER_R)?);
            // a cell per lane: lane 0's the one-lane graphs' own, the others' planned with the lanes
            let cells = steer_rt::lane_cells(dose, engine.lanes.as_ref().map_or(&[][..], |rt| &rt.steer_cells));
            engine.steer = Some(steer_rt::G4Steer::new(st, at.layer, &cells, x, r));
            // every cell holds dose 0 until a request sets its own
            for lane in 0..cells.len() {
                engine.steer_write(lane, 0.0)?;
            }
        }
        if let Some(w) = &tap_want {
            // the radar reads each lane's key cache of its layer (a layer without keys of its own:
            // its source layer's)
            let kcaches = ins_rt::radar_kcaches(&engine.dims, w, &engine.kv_addr, engine.lanes.as_ref())?;
            let mut t = crate::engine::insight::Taps::build(w, &tap_model, &engine.step_act_addr, kcaches, &engine.dev, engine.verbose)?;
            // (the verify steps of a drafter write the one-row step's tensors, at more rows)
            t.add_path(ins_rt::Path::Verify, &engine.step_act_addr, &[String::new()]);
            if let Some(rt) = engine.lanes.as_ref() {
                t.add_path(ins_rt::Path::Batched, &rt.base, &lanes_rt::tap_prefixes(rt.n));
            }
            engine.insight = Some(t);
        }
        engine.live.set_phase("idle", "ready");
        crate::hostmem::trim_allocator_heap();
        Ok(Some(engine))
    }

    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// The image settings when the engine was loaded with image input.
    pub fn vision_spec(&self) -> Option<&crate::vision::VisionSpec> {
        self.vision.as_ref().map(|v| v.spec())
    }

    /// Hands the images of the next request to the engine, in prompt order.
    pub fn set_request_images(
        &mut self,
        images: Vec<crate::vision::PreparedImage>,
    ) -> Result<(), String> {
        match self.vision.as_mut() {
            Some(v) => v.set_request_images(images),
            None if images.is_empty() => Ok(()),
            None => Err("this engine was loaded without image input".into()),
        }
    }

    /// Image timings of the last request (`None`: it had no images).
    pub fn last_vision_report(&self) -> Option<crate::vision::VisionReport> {
        self.vision.as_ref().and_then(|v| v.last_report())
    }

    /// Soft tokens of the last image request read back from HBM (`tokens x hidden` BF16).
    pub fn read_vision_embeddings(&self) -> Result<Vec<u8>, String> {
        self.vision
            .as_ref()
            .ok_or("this engine was loaded without image input")?
            .read_features(&self.dev)
    }

    /// What the engine takes of audio when it was loaded with audio input.
    pub fn audio_budget(&self) -> Option<audio::AudioBudget> {
        self.audio.as_ref().map(|a| a.geo.budget)
    }

    /// Hands the audio clips of the next request to the engine, in prompt order (refused with the
    /// numbers when the plan does not hold them).
    pub fn set_request_audio(&mut self, clips: Vec<crate::audio::ClipFeatures>) -> Result<(), String> {
        match self.audio.as_mut() {
            Some(a) => a.set_request_clips(clips),
            None if clips.is_empty() => Ok(()),
            None if self.spec.gemma4.as_ref().is_some_and(|g| g.has_audio) => {
                Err("this engine was loaded without audio input (--audio-max-tokens 0 or no image path)".into())
            }
            None => Err("this model has no audio input".into()),
        }
    }

    /// Encoder timings of the last request (`None`: it had no clips).
    pub fn last_audio_report(&self) -> Option<audio::run::AudioReport> {
        self.audio.as_ref().and_then(|a| a.last_report())
    }

    /// Soft tokens of the last request's clips read back from HBM (`tokens x hidden` BF16).
    pub fn read_audio_embeddings(&self) -> Result<Vec<u8>, String> {
        self.audio
            .as_ref()
            .ok_or("this engine was loaded without audio input")?
            .read_features(&self.dev)
    }

    /// Lays the request's images and clips over its prompt: the image placeholder runs must be
    /// the images' tokens in order and the audio runs the clips' (one run each). Sets the
    /// prefill's feature columns and image blocks and returns the media in prompt order with the
    /// column each one's encoder writes. Takes the pending media (also when it fails).
    fn begin_media(&mut self, prompt_ids: &[i32]) -> Result<Vec<(MediaItem, u64)>, String> {
        let images = self.vision.as_mut().map(|v| v.take_pending()).unwrap_or_default();
        let clips = self.audio.as_mut().map(|a| a.take_pending()).unwrap_or_default();
        let image_pad = self.vision.as_ref().map(|v| v.spec().image_token_id);
        let audio_pad = self
            .audio
            .as_ref()
            .and_then(|_| self.spec.gemma4.as_ref())
            .map(|g| g.audio_token_id);
        let runs = audio::media_runs(prompt_ids, image_pad, audio_pad);
        if runs.is_empty() && images.is_empty() && clips.is_empty() {
            return Ok(Vec::new());
        }
        let n_img = runs.iter().filter(|r| r.kind == audio::MediaKind::Image).count();
        let n_aud = runs.len() - n_img;
        if !crate::verified::ikv_rows_match(n_img as u64, images.len() as u64)
            || !crate::verified::ikv_rows_match(n_aud as u64, clips.len() as u64)
        {
            return Err(format!(
                "the prompt has {n_img} image and {n_aud} audio placeholder runs for {} images and {} audio clips",
                images.len(),
                clips.len()
            ));
        }
        let (mut images, mut clips) = (images.into_iter(), clips.into_iter());
        let mut items = Vec::with_capacity(runs.len());
        for (k, r) in runs.iter().enumerate() {
            let (item, tokens) = match r.kind {
                audio::MediaKind::Image => {
                    let im = images.next().expect("counted");
                    let t = im.n_tokens() as u64;
                    (MediaItem::Image(im), t)
                }
                audio::MediaKind::Audio => {
                    let c = clips.next().expect("counted");
                    let t = c.tokens as u64;
                    (MediaItem::Audio(c), t)
                }
            };
            if !crate::verified::ikv_rows_match(r.len as u64, tokens) {
                return Err(format!(
                    "placeholder run {k} ({:?} at row {}): {} rows for {tokens} soft tokens",
                    r.kind, r.start, r.len
                ));
            }
            items.push((item, r.col));
        }
        let spans: Vec<(usize, usize)> = runs.iter().map(|r| (r.start, r.len)).collect();
        // only images attend their block both ways (the sizes that do); audio rows are causal
        let blocks: Vec<(usize, usize)> = runs
            .iter()
            .filter(|r| r.kind == audio::MediaKind::Image)
            .map(|r| (r.start, r.len))
            .collect();
        let v = self
            .vision
            .as_mut()
            .ok_or("a request with media on an engine without the image path's feature buffer")?;
        v.req = Some(vision::run::VisRequest {
            fidx: vision::run::feature_rows(prompt_ids.len(), &spans),
            blocks,
        });
        Ok(items)
    }

    pub fn max_ctx(&self) -> u64 {
        self.max_ctx
    }

    /// Prefill tile the memory plan settled on.
    pub fn prefill_tile(&self) -> u64 {
        self.prefill_tile
    }

    /// Reader of this engine's measured live `profile` block.
    pub fn live_profile(&self) -> crate::live_report::ProfileHandle {
        self.live.profile_handle()
    }

    /// The speculative runtime this engine was loaded with (`None`: a `K = 0` engine). The
    /// size's own drafter drafts one token per pass, as an MTP head does (`mtp`); a block
    /// drafter is reported under the block drafters' name.
    pub fn spec_info(&self) -> Option<super::qwen3::spec::readout::SpecInfo> {
        let cfg = self.specrt.as_ref()?.cfg();
        let mut draft_k = cfg.ks.clone();
        draft_k.sort_unstable_by(|a, b| b.cmp(a));
        Some(super::qwen3::spec::readout::SpecInfo {
            method: match cfg.drafter {
                spec::G4Drafter::Assist(_) => "mtp",
                spec::G4Drafter::DFlash(_) => "dflash2",
            },
            draft_k,
            samples: true,
            tree: None,
            drafter_matrix: None,
        })
    }

    pub(super) fn synapse_device_id(&self) -> u32 {
        self.dev.device_id()
    }

    /// Exact HBM ledger bytes `[weights, global K/V caches, sliding rings, scratch, workspace]`.
    pub fn hbm_bytes(&self) -> [u64; 5] {
        self.hbm_bytes
    }

    /// Optional shared teardown status populated if [`Drop`] cannot confirm clean device release.
    pub fn teardown_status(&self) -> Option<Arc<std::sync::Mutex<Option<String>>>> {
        Some(self.dev.teardown_status_handle())
    }

    /// Whether a failed stream drain (the device's sticky undrained flag, which every failed
    /// stream sync sets) or an abandoned staging buffer left the device unsafe to reuse: the
    /// server drops a poisoned engine instead of serving the next request with it.
    pub fn is_poisoned(&self) -> bool {
        g4_poisoned(self.dev.is_undrained(), self.stage_io.is_empty())
    }

    /// Keeps the pinned host buffers mapped (no `synHostFree`) when teardown cannot prove the
    /// streams drained. Recipes need no step here: a launched recipe skips `synRecipeDestroy`
    /// by itself once the device is marked undrained.
    fn preserve_pinned_for_teardown(&mut self) {
        self.stage_io.leak_for_device_teardown();
        if let Some(v) = self.vision.as_mut() {
            v.leak_pinned_for_device_teardown();
        }
        if let Some(a) = self.audio.as_mut() {
            a.leak_pinned_for_device_teardown();
        }
    }

    /// The activation-scale table of a calibration load (`EngineConfig::fp8_calibrate`): the
    /// running maxima over every prefill so far. `None`: not a calibration load.
    pub fn fp8_calibration(&self) -> Option<BTreeMap<String, crate::fp8::ActScale>> {
        self.calib.as_ref().map(ActCalibrator::table)
    }

    /// Turns the loaded drafter off or on for the requests that follow (a self-check runs a
    /// request both ways in one process).
    pub fn set_speculative(&mut self, on: bool) -> Result<(), String> {
        if self.specrt.is_none() {
            return Err("this engine was loaded without a drafter (--spec)".into());
        }
        self.spec_on = on;
        Ok(())
    }

    fn precision_label(&self) -> &'static str {
        if self.dims.fp8 {
            "FP8"
        } else {
            "BF16"
        }
    }

    fn compile(&self, gb: &GraphBuilder, what: &str) -> Result<CompiledRecipe, String> {
        graph_shared::compile_bound(gb, &self.dev, &self.cache, &self.driver_version, self.verbose, what)
    }

    /// Pre-validates the one binding list of a decode-step recipe.
    fn prepare_step_parity(&self, r: &CompiledRecipe, parity: usize) -> Result<PreparedLaunch, String> {
        self.prepare_step_at(r, parity, 0)
    }

    /// Step taps: the launches of step recipe `r` bound to the tapped tensors' further buffers
    /// (buffer `1..`, each in both parities); none without taps.
    fn prepare_step_taps(&self, r: &CompiledRecipe) -> Result<Vec<[PreparedLaunch; 2]>, String> {
        if self.step_tap_names.is_empty() {
            return Ok(Vec::new());
        }
        (1..crate::engine::insight::tap_slots())
            .map(|slot| Ok([self.prepare_step_at(r, 0, slot)?, self.prepare_step_at(r, 1, slot)?]))
            .collect()
    }

    /// The step recipe of `bucket` and its launch of `parity`, writing buffer `slot` of the
    /// tapped tensors (0: their own; only a load with taps has the others).
    fn step_launch(&self, sampled: bool, bucket: u64, parity: usize, slot: u64) -> (&CompiledRecipe, &PreparedLaunch) {
        let (r, fb) = if sampled {
            (&self.step_samp_recipes[&bucket], &self.step_samp_fb[&bucket])
        } else {
            (&self.step_recipes[&bucket], &self.step_fb[&bucket])
        };
        match slot {
            0 => (r, &fb[parity]),
            s => (r, &self.step_tap_fb[&(sampled, bucket)][s as usize - 1][parity]),
        }
    }

    /// Parity `p` of a step recipe: parity 1 reads its token from the buffer parity 0 wrote
    /// its token to (and the second cursor), so it can be enqueued before that token is read.
    /// It writes buffer `slot` of the tapped tensors (step taps; 0: their own).
    fn prepare_step_at(
        &self,
        r: &CompiledRecipe,
        parity: usize,
        slot: u64,
    ) -> Result<PreparedLaunch, String> {
        let mut pool = BTreeMap::new();
        for (k, &v) in &self.weights_addr {
            pool.insert(k.clone(), v);
        }
        for (k, &(v, _)) in &self.kv_addr {
            pool.insert(k.clone(), v);
        }
        for (k, &v) in &self.step_act_addr {
            pool.insert(k.clone(), v);
        }
        if parity == 1 {
            let ids = *self.step_act_addr.get("ids").ok_or("missing step 'ids'")?;
            let tokens = *self
                .step_act_addr
                .get("tokens")
                .ok_or("missing step 'tokens'")?;
            let cursor_b = *self
                .step_act_addr
                .get("cursor_b")
                .ok_or("missing step 'cursor_b'")?;
            pool.insert("ids".into(), tokens);
            pool.insert("tokens".into(), ids);
            pool.insert("cursor".into(), cursor_b);
        }
        crate::engine::insight::bind_slot(&self.step_tap_names, &self.step_act_addr, slot, &mut pool);
        let exact = select_exact_bindings(r, &pool)?;
        r.prepare_launch(&exact)
            .map_err(|e| format!("prepare decode step launch: {e}"))
    }

    pub fn lanes(&self) -> usize {
        self.lanes.as_ref().map_or(1, |rt| rt.n)
    }

    /// Policy value for [`Self::vision_shares_decode_rope`]: always `true` because Gemma 4 holds
    /// engine-wide request media state (`set_request_images` / `set_request_audio`) across lanes.
    pub const fn vision_shares_decode_rope_policy() -> bool {
        true
    }

    /// Whether this engine requires exclusive lane admission for requests with images.
    pub const fn vision_shares_decode_rope(&self) -> bool {
        Self::vision_shares_decode_rope_policy()
    }

    pub fn serve_lanes(&mut self, feed: &mut dyn crate::engine::LaneFeed) -> Result<(), String> {
        if self.lanes.is_some() {
            lanes_rt::serve(self, feed)
        } else {
            crate::engine::serve_lanes_serially(self, feed)
        }
    }

    pub(super) fn decode_recipes(&self) -> Vec<super::DecodeRecipe> {
        let mut jobs = Vec::new();
        if self.samp_ready && self.head_samp.is_none() {
            jobs.push(super::DecodeRecipe::GemmaSampledHead);
        }
        for nch in recipes::step_buckets(self.max_chunks) {
            if !self.step_recipes.contains_key(&nch) {
                jobs.push(super::DecodeRecipe::Plain(nch));
            }
            if self.samp_ready && !self.step_samp_recipes.contains_key(&nch) {
                jobs.push(super::DecodeRecipe::Sampled(nch));
            }
            if let Some(rt) = &self.specrt {
                jobs.extend(rt.decode_jobs(nch, nch == self.max_chunks));
            }
        }
        if let Some(rt) = &self.lanes {
            jobs.extend(rt.deferred_steps(self.max_chunks));
        }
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
        Ok(match *job {
            super::DecodeRecipe::Plain(nch) => {
                build_step_graph(&self.dims, self.max_ctx, nch, &self.elf_hashes)
            }
            super::DecodeRecipe::Sampled(nch) => {
                if !self.samp_ready {
                    return Err("Gemma 4 on-card sampler unavailable".into());
                }
                build_step_samp_graph(&self.dims, self.max_ctx, nch, &self.samp_elf_hashes)
            }
            super::DecodeRecipe::GemmaSampledHead => {
                if !self.samp_ready {
                    return Err("Gemma 4 on-card sampler unavailable".into());
                }
                build_head_samp_graph(&self.dims, &self.samp_elf_hashes)
            }
            super::DecodeRecipe::Lane(ref rows, nch, sampled) => {
                let rt = self
                    .lanes
                    .as_ref()
                    .ok_or("no Gemma 4 batched lane recipe runtime")?;
                let key = lanes_rt::G4StepKey {
                    b: rows.len() as u64,
                    t: 1,
                    kd: 0,
                    nch,
                    sampled,
                };
                rt.family.graph(
                    &self.dims,
                    self.specrt.as_ref().map(|r| r.cfg()),
                    self.max_ctx,
                    &key,
                )?
            }
            super::DecodeRecipe::GemmaLane {
                b,
                t,
                kd,
                nch,
                sampled,
            } => {
                let rt = self
                    .lanes
                    .as_ref()
                    .ok_or("no Gemma 4 batched speculative lane recipe runtime")?;
                let key = lanes_rt::G4StepKey {
                    b,
                    t,
                    kd,
                    nch,
                    sampled,
                };
                rt.family.graph(
                    &self.dims,
                    self.specrt.as_ref().map(|r| r.cfg()),
                    self.max_ctx,
                    &key,
                )?
            }
            _ => self.specrt.as_ref()
                .and_then(|rt| rt.decode_graph(&self.dims, self.max_ctx, job))
                .ok_or("invalid Gemma 4 decode recipe key")?,
        })
    }

    fn ensure_head_samp(&mut self) -> Result<f64, String> {
        if self.head_samp.is_some() {
            return Ok(0.0);
        }
        let t0 = Instant::now();
        let gb = self.describe_decode_recipe(&super::DecodeRecipe::GemmaSampledHead)?;
        let r = self.compile(&gb, "sampled head")?;
        self.head_samp = Some(r);
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    fn ensure_step_mode(&mut self, bucket: u64, sampled: bool) -> Result<(), String> {
        if sampled && self.samp_ready {
            if self.step_samp_recipes.contains_key(&bucket) {
                return Ok(());
            }
            let gb = self.describe_decode_recipe(&super::DecodeRecipe::Sampled(bucket))?;
            let r = self.compile(&gb, &format!("sampled decode step ({bucket} chunks)"))?;
            let ahead = [
                self.prepare_step_parity(&r, 0)?,
                self.prepare_step_parity(&r, 1)?,
            ];
            let taps = self.prepare_step_taps(&r)?;
            if !taps.is_empty() {
                self.step_tap_fb.insert((true, bucket), taps);
            }
            self.step_samp_recipes.insert(bucket, r);
            self.step_samp_fb.insert(bucket, ahead);
            return Ok(());
        }
        if self.step_recipes.contains_key(&bucket) {
            return Ok(());
        }
        let gb = self.describe_decode_recipe(&super::DecodeRecipe::Plain(bucket))?;
        let r = self.compile(&gb, &format!("decode step ({bucket} chunks)"))?;
        let ahead = [
            self.prepare_step_parity(&r, 0)?,
            self.prepare_step_parity(&r, 1)?,
        ];
        let taps = self.prepare_step_taps(&r)?;
        if !taps.is_empty() {
            self.step_tap_fb.insert((false, bucket), taps);
        }
        self.step_recipes.insert(bucket, r);
        self.step_fb.insert(bucket, ahead);
        Ok(())
    }

    /// Enqueue-ahead `K = 0` decode (greedy, or sampled with the on-card sampler): the next step
    /// is queued while the current one runs and reads its token on the card (parity bindings).
    /// Whether a request may take this loop, and when one more step may be queued, is
    /// `verified/step_ahead.bend` — the same laws the Qwen loop uses. Sampled requests wait for
    /// `step_k0_hold` tokens (`--k0-hold`) before queuing a second step so short answers end
    /// without draining an extra step. A step queued behind the one that ends the answer runs to
    /// its end and its token is dropped.
    #[allow(clippy::too_many_arguments)]
    fn decode_ahead(
        &mut self,
        prompt_len: usize,
        params: &GenParams,
        budget: &mut SequenceBudget,
        is_eos: &impl Fn(i32) -> bool,
        is_cancelled: &impl Fn() -> bool,
        on_token: &mut impl FnMut(i32),
        generated: &mut Vec<i32>,
        first_tok: i32,
        sampled: bool,
    ) -> Result<(usize, f64, bool, bool), String> {
        let ids = *self.step_act_addr.get("ids").ok_or("missing step 'ids'")?;
        let tokens = *self
            .step_act_addr
            .get("tokens")
            .ok_or("missing step 'tokens'")?;
        let cursor = *self
            .step_act_addr
            .get("cursor")
            .ok_or("missing step 'cursor'")?;
        let cursor_b = *self
            .step_act_addr
            .get("cursor_b")
            .ok_or("missing step 'cursor_b'")?;
        let tok_out = [tokens, ids];
        let cur = [cursor, cursor_b];
        let hold = if sampled { self.step_k0_hold } else { 0 };
        // a bucket compiled on first use is not decode time
        self.ensure_step_mode(
            step_bucket(
                (prompt_len as u64 + 1).div_ceil(G4_CHUNK),
                self.max_chunks,
            ),
            sampled,
        )?;
        let mk = |eng: &Self| {
            eng.dev
                .create_event(false)
                .map_err(|e| format!("create step event: {e}"))
        };
        let mut events = [mk(self)?, mk(self)?];
        {
            let buf = self.stage_io.as_mut_slice();
            buf[0..4].copy_from_slice(&first_tok.to_le_bytes());
            buf[64..68].copy_from_slice(&(prompt_len as i32).to_le_bytes());
            self.dev
                .copy_h2d_pinned_batch_sync(&self.stage_io, &[(0, 4, ids), (64, 4, cursor)])
                .map_err(|e| format!("write first step inputs H2D: {e}"))?;
        }
        let t0 = Instant::now();
        let mut compile_ms = 0.0f64;
        let mut steps = 0usize;
        let mut launched = 0usize;
        let mut p = 0usize;
        let mut eos = false;
        let mut cancel = false;
        // (parity, bucket, step-tap launch) of each queued step, oldest first
        let mut flights: std::collections::VecDeque<(usize, u64, ins_rt::Launch)> =
            std::collections::VecDeque::new();
        // the token the oldest queued step reads
        let mut tok_in = first_tok;
        // steering: the live control changed the dose; nothing is launched until the queued
        // steps are collected and the dose is written
        let mut dose_due = false;
        let res = (|| -> Result<(), String> {
            loop {
                dose_due = dose_due || self.steer_changed();
                if dose_due && flights.is_empty() {
                    self.steer_apply_change()?;
                    dose_due = false;
                }
                while !dose_due
                    && crate::verified::step_ahead_may_launch(
                    flights.len() as u64,
                    budget.remaining(),
                    steps as u64,
                    hold,
                    2,
                ) {
                    if is_cancelled() {
                        cancel = true;
                        break;
                    }
                    let cursor_val = (prompt_len + launched) as u64;
                    let bucket = step_bucket((cursor_val + 1).div_ceil(G4_CHUNK), self.max_chunks);
                    // a bucket compiled on first use is not decode time (as in the plain loop)
                    let t_rec = Instant::now();
                    self.ensure_step_mode(bucket, sampled)?;
                    compile_ms += t_rec.elapsed().as_secs_f64() * 1000.0;
                    if launched > 0 {
                        // the last step that read this cursor (two launches back) is collected
                        self.write_i32_scalar(cur[p], cursor_val as i32)?;
                    }
                    // step taps: the launch's buffer of the tapped tensors (ring of four)
                    let tl = ins_rt::launch(self, true, p);
                    let (recipe, prep) = self.step_launch(sampled, bucket, p, tl.slot);
                    self.live.launch_begin_with(bucket, || {
                        readout::decode_step(&self.dims, self.max_ctx, bucket)
                    });
                    recipe
                        .launch_prepared(&self.dev, prep)
                        .map_err(|e| {
                            format!("launch decode step {launched} (cursor={cursor_val}): {e}")
                        })?;
                    self.live.launch_submitted();
                    events[p]
                        .record_compute(&self.dev)
                        .map_err(|e| format!("record step event: {e}"))?;
                    flights.push_back((p, bucket, tl));
                    p ^= 1;
                    launched += 1;
                }
                let Some((fp, _bucket, tl)) = flights.pop_front() else {
                    break;
                };
                if cancel {
                    flights.push_front((fp, _bucket, tl));
                    break;
                }
                events[fp]
                    .synchronize()
                    .map_err(|e| format!("wait decode step {steps}: {e}"))?;
                let tok = self.read_i32_scalar(tok_out[fp])?;
                let at = (prompt_len + steps) as u64;
                ins_rt::step(self, ins_rt::Path::K0, tl, 1, at, tok_in, &[tok], 1)?;
                tok_in = tok;
                steps += 1;
                budget.record_emitted(1);
                generated.push(tok);
                self.live.step(1, 0, 0);
                on_token(tok);
                if params.stop_on_eos && is_eos(tok) {
                    eos = true;
                    break;
                }
                if budget.remaining() == 0 {
                    break;
                }
            }
            Ok(())
        })();
        // never return with a launch queued: a queued step runs to its end, token dropped
        if !flights.is_empty() {
            let drained = self.sync_compute("drain decode steps");
            res.and(drained)?;
        } else {
            res?;
        }
        let _ = &mut events;
        Ok((
            steps,
            (t0.elapsed().as_secs_f64() * 1000.0 - compile_ms).max(0.0),
            eos,
            cancel,
        ))
    }


    /// Compiles (or loads) a prefill recipe on first use.
    fn ensure_pf(&mut self, r: recipes::PfRecipe) -> Result<(), String> {
        use recipes::PfRecipe;
        match r {
            PfRecipe::Embed(t) => self.ensure_embed(t),
            PfRecipe::Final(t) => self.ensure_final(t),
            PfRecipe::Layer(kind, t, nch) => self.ensure_layer(kind, t, nch),
            PfRecipe::Vis(kind, t) => self.ensure_vis(kind, t),
        }
    }

    fn pf_graph(&self, r: recipes::PfRecipe) -> Result<GraphBuilder, String> {
        recipes::pf_graph(&self.dims, self.max_ctx, &self.elf_hashes, None, r)
    }

    fn ensure_embed(&mut self, t: u64) -> Result<(), String> {
        if !self.embed_recipes.contains_key(&t) {
            let gb = self.pf_graph(recipes::PfRecipe::Embed(t))?;
            let r = self.compile(&gb, &format!("embed T={t}"))?;
            self.embed_recipes.insert(t, r);
        }
        Ok(())
    }

    fn ensure_final(&mut self, t: u64) -> Result<(), String> {
        if !self.final_recipes.contains_key(&t) {
            let gb = self.pf_graph(recipes::PfRecipe::Final(t))?;
            let r = self.compile(&gb, &format!("final norm T={t}"))?;
            self.final_recipes.insert(t, r);
        }
        Ok(())
    }

    fn ensure_layer(&mut self, kind: G4LayerKind, t: u64, nch: u64) -> Result<(), String> {
        let key = recipes::layer_key(kind, t, nch);
        if !self.layer_recipes.contains_key(&key) {
            let gb = self.pf_graph(recipes::PfRecipe::Layer(kind, t, nch))?;
            let r = self.compile(&gb, &format!("prefill layer {kind:?} T={t} C={nch}"))?;
            self.layer_recipes.insert(key, r);
        }
        Ok(())
    }

    /// Where layer `l` of a prefill tile reads its input and writes its output: the two tile
    /// buffers in turn, except that a layer a block drafter taps writes its output to the tap's
    /// buffer (and the next layer reads it from there).
    fn prefill_io(&self, l: usize) -> (u64, u64) {
        let (x_in, x_out) = (self.pf_x[l % 2], self.pf_x[(l + 1) % 2]);
        match &self.specrt {
            Some(rt) => rt.prefill_io(&self.step_act_addr, l, x_in, x_out),
            None => (x_in, x_out),
        }
    }

    /// Launches layer `l` of a prefill tile of `t` rows (`nch`: chunks a global layer reads).
    fn launch_prefill_layer(&mut self, l: usize, t: u64, nch: u64) -> Result<(), String> {
        self.launch_prefill_layer_steered(l, t, nch).map(|_| ())
    }

    /// [`Self::launch_prefill_layer`], and after the steered layer its projection; what the
    /// prompt boundary's reading said (`steer_rt::Boundary`; `Go` without steering).
    fn launch_prefill_layer_steered(&mut self, l: usize, t: u64, nch: u64) -> Result<steer_rt::Boundary, String> {
        let d = &self.dims;
        let kind = d.kind(l);
        let glob = kind.is_global();
        let key = recipes::layer_key(kind, t, nch);
        let nkey = key.2;
        let recipe = &self.layer_recipes[&key];
        let fresh = !matches!(&self.pf_prepared[l], Some((pt, pn, _)) if *pt == t && *pn == nkey);
        if fresh {
            let mut pool = self.pf_scratch.clone();
            let (x_in, x_out) = self.prefill_io(l);
            pool.insert("x_in".into(), x_in);
            // (the steered layer writes the buffer the projection reads)
            pool.insert("L_out".into(), self.steer_layer_out(l, x_out));
            pool.insert("cursor".into(), self.pf_cursor);
            let (rc, rs) = rope_names(glob);
            pool.insert(rc.into(), self.weights_addr[rc]);
            pool.insert(rs.into(), self.weights_addr[rs]);
            if d.ple > 0 {
                pool.insert("L_pli".into(), self.pf_ple + (l as u64) * d.ple * t * 2);
            }
            // every device tensor of layer `l` (weights, and for FP8 its scales) under its
            // generic name
            let lp = format!("L{l}_");
            for (name, &addr) in self
                .weights_addr
                .range(lp.clone()..)
                .take_while(|(name, _)| name.starts_with(&lp))
            {
                pool.insert(format!("L_{}", &name[lp.len()..]), addr);
            }
            let src = d.kv_source(l);
            let (kk, vk) = kv_names(glob);
            pool.insert(format!("L_{kk}"), self.kv_addr[&format!("L{src}_{kk}")].0);
            pool.insert(format!("L_{vk}"), self.kv_addr[&format!("L{src}_{vk}")].0);
            let exact = select_exact_bindings(recipe, &pool)?;
            let prepared = recipe
                .prepare_launch(&exact)
                .map_err(|e| format!("prepare prefill layer {l} T={t}: {e}"))?;
            self.pf_prepared[l] = Some((t, nkey, prepared));
        }
        let prepared = &self.pf_prepared[l].as_ref().expect("prepared above").2;
        recipe
            .launch_prepared(&self.dev, prepared)
            .map_err(|e| format!("launch prefill layer {l} T={t} C={nch}: {e}"))?;
        if self.steer.is_none() {
            return Ok(steer_rt::Boundary::Go);
        }
        let x_out = self.prefill_io(l).1;
        self.steer_after_layer(l, t, x_out)
    }

    fn sync_compute(&self, what: &str) -> Result<(), String> {
        graph_shared::sync_compute(&self.dev, what)
    }

    fn write_i32_scalar(&mut self, hbm_addr: u64, val: i32) -> Result<(), String> {
        graph_shared::write_i32_scalar(&self.dev, &mut self.stage_io, hbm_addr, val)
    }

    fn read_i32_scalar(&mut self, hbm_addr: u64) -> Result<i32, String> {
        graph_shared::read_i32_scalar(&self.dev, &mut self.stage_io, hbm_addr)
    }

    fn dev_sample_params(&self, params: &GenParams) -> crate::sampler::DevSampleParams {
        draw_params(params, self.spec.vocab)
    }

    /// Uploads sampler parameters and the starting sequence index (`prompt_len - 1`) once per
    /// sampled request before prefill readout.
    fn begin_samp_request(&mut self, params: &GenParams, prompt_len: usize) -> Result<(), String> {
        let d = self.dev_sample_params(params);
        let af = *self
            .step_act_addr
            .get(crate::engine::sampler::SAMP_F)
            .ok_or("missing step 'samp_f'")?;
        let ai = *self
            .step_act_addr
            .get(crate::engine::sampler::SAMP_I)
            .ok_or("missing step 'samp_i'")?;
        let ap = *self
            .step_act_addr
            .get(crate::engine::sampler::SAMP_POS0)
            .ok_or("missing step 'samp_pos0'")?;
        graph_shared::upload_sampler_params(&self.dev, &mut self.stage_io, &d, [af, ai, ap], prompt_len)
    }

    /// `GAUDIUM_PREFILL_LOGITS_DUMP=<dir>` (a grading tool, `tools/steer/dimmer.py card`): writes
    /// the logits row the prefill computed for the token after the prompt (BF16, little-endian,
    /// one value per vocabulary entry) to `<dir>/logits-<n>.bf16`, `n` counting this process's
    /// requests from 0. The readout is synchronised; nothing is launched while the row is read.
    fn dump_prefill_logits(&mut self) -> Result<(), String> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let Some(dir) = std::env::var_os("GAUDIUM_PREFILL_LOGITS_DUMP").filter(|d| !d.is_empty()) else {
            return Ok(());
        };
        let bytes = self.spec.vocab as usize * 2;
        let addr = *self.pf_scratch.get("logits").ok_or("GAUDIUM_PREFILL_LOGITS_DUMP: this load has no prefill logits row")?;
        self.dev.copy_d2h_pinned_sync(addr, &mut self.stage_io, bytes).map_err(|e| format!("GAUDIUM_PREFILL_LOGITS_DUMP: read the logits row: {e}"))?;
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let file = std::path::Path::new(&dir).join(format!("logits-{n}.bf16"));
        // (written under another name first: a reader that lists the directory sees whole files)
        let part = file.with_extension("part");
        std::fs::write(&part, &self.stage_io.as_slice()[..bytes]).and_then(|()| std::fs::rename(&part, &file)).map_err(|e| format!("GAUDIUM_PREFILL_LOGITS_DUMP: {}: {e}", file.display()))
    }

    /// Under teacher forcing, the token generation continues with at generated position `pos`:
    /// the forced one (its fork and exact negative log-likelihood recorded from the capped logits
    /// row at `logits_hbm`), else `engine_tok`.
    fn apply_force(
        &mut self,
        params: &GenParams,
        pos: usize,
        engine_tok: i32,
        logits_hbm: u64,
        forcing: &mut crate::engine::teacher_force::Forcing,
    ) -> Result<i32, String> {
        let Some(forced) = crate::engine::teacher_force::Forcing::forced_at(params, pos) else {
            return Ok(engine_tok);
        };
        let bytes = self.spec.vocab as usize * 2;
        self.dev
            .copy_d2h_pinned_sync(logits_hbm, &mut self.stage_io, bytes)
            .map_err(|e| format!("read logits D2H (teacher force): {e}"))?;
        // (the card applied the soft cap already: `append_g4_logits_as`)
        Ok(forcing.record(pos, engine_tok, forced, &self.stage_io.as_slice()[..bytes], 0.0))
    }

    /// Logprobs: `token`'s entry from the row at `logits_hbm` (synchronised; the head graph has
    /// already soft-capped it) to the request's tap (nothing when it does not ask).
    fn push_logprob(&mut self, logits_hbm: u64, params: &GenParams, token: i32) -> Result<(), String> {
        let sp = self.dev_sample_params(params);
        graph_shared::push_synced_logprob(
            &self.dev,
            &mut self.stage_io,
            params.logprobs.as_ref(),
            logits_hbm,
            self.spec.vocab,
            0.0,
            &sp,
            token,
        )
    }

    fn sample_from_logits(
        &mut self,
        logits_hbm: u64,
        params: &GenParams,
        seq_pos: u32,
    ) -> Result<i32, String> {
        let bf16 = self.read_logits_row(logits_hbm, seq_pos)?;
        let dev_sp = self.dev_sample_params(params);
        Ok(sample_row(&bf16, &dev_sp, 0, seq_pos, true).token as i32)
    }

    /// The BF16 logits row at `logits_hbm` (the row of input position `seq_pos`), read to the
    /// host.
    fn read_logits_row(&mut self, logits_hbm: u64, seq_pos: u32) -> Result<Vec<u16>, String> {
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
        // `--circuit-breaker`: a NaN or an infinity in a row the host read ends the request
        if let Some(crate::circuit_breaker::Verdict::End(msg)) = self.breaker.as_ref().map(|b| b.logits(&bf16, u64::from(seq_pos))) {
            return Err(msg);
        }
        Ok(bf16)
    }

    /// Runs prefill + autoregressive decode, calling `on_token` per generated token. `cancel` is
    /// checked only between synced launches, so no Synapse launch is ever left queued.
    pub fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        mut on_token: impl FnMut(i32),
    ) -> Result<GenReport, String> {
        if self.is_poisoned() {
            return Err(
                "Gemma 4 engine is poisoned after a failed stream drain; reload the model".into(),
            );
        }
        // image and audio input: the request's media (taken even when the request fails) against
        // its placeholder rows
        let images = self.begin_media(prompt_ids)?;
        if !images.is_empty() && self.calib.is_some() {
            return Err("a calibration load takes text prompts only".into());
        }
        if prompt_ids.is_empty() {
            return Err("prompt must contain at least 1 token".into());
        }
        // penalties, logit_bias and a grammar: the host picks each token from the row it reads
        // back (`engine::host_pick::Picker`, as the Qwen4 paths), at K=0 (`run_generate_inner`)
        if let Some(&bad) = prompt_ids
            .iter()
            .find(|&&id| id < 0 || (id as u64) >= self.spec.vocab)
        {
            return Err(format!(
                "prompt token id {bad} is outside the vocabulary (0..{})",
                self.spec.vocab
            ));
        }
        crate::engine::teacher_force::check_forced_tokens(
            params.force_tokens.as_deref(),
            self.spec.vocab,
            params.temperature,
        )?;
        let mut budget =
            SequenceBudget::admit(prompt_ids.len() as u64, Some(params.max_new), self.max_ctx)
                .map_err(|e| format!("SequenceBudget rejected prompt/max_new: {e:?}"))?;

        let mut eos_ids = self.eos_ids.clone();
        for &id in &params.extra_eos_ids {
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }
        let is_eos = |tok: i32| eos_ids.contains(&tok);
        // `--circuit-breaker`: the request's watcher; a request it ends stops as a cancelled one
        // does (after its last synced launch), and its tokens go through the loop detector
        self.breaker = crate::circuit_breaker::Breaker::begin();
        let breaker = self.breaker.clone();
        let is_cancelled = || {
            cancel.is_some_and(|c| c.load(Ordering::Relaxed)) || breaker.as_ref().is_some_and(|b| b.ended())
        };
        let mut watched = |tok: i32| match &breaker {
            Some(b) if b.ended() => {}
            Some(b) if matches!(b.token(tok), crate::circuit_breaker::Verdict::End(_)) => {}
            _ => on_token(tok),
        };
        // step taps: the request tells them its prompt before the prefill writes the caches (of
        // the active lane, whose caches the engine's buffers hold); a request that fails here is
        // the breaker's fault event and ends the taps' request, as every later failure does
        let tap_lane = ins_rt::active_lane(self);
        // (steering: the request's control and the dose its prefill starts with)
        let began = ins_rt::begin_request_on(self, tap_lane, prompt_ids, params.insight.clone(), params.steer_ask(), breaker.clone()).and_then(|()| self.steer_begin(prompt_ids, !images.is_empty(), params.steer.clone()));
        if let Err(e) = began {
            if let Some(b) = &breaker {
                b.fault(&e);
            }
            self.breaker = None;
            let _ = ins_rt::end_request_on(self, tap_lane);
            return Err(e);
        }

        let prec = self.precision_label();
        // the drafter runs unless the request opted out of speculation (`gaudium_method: "0"`)
        let drafts = crate::verified::spec_request_runs_drafter(
            self.specrt.is_some() && self.spec_on,
            // logprobs: read in the plain loop, which synchronises on every row
            params.non_speculative || params.logprobs.is_some() || params.host_picked(),
        ) && crate::circuit_breaker::fast_paths_kept();
        let method_label = if let Some(rt) = self.specrt.as_ref().filter(|_| drafts) {
            rt.method_label(self.dims.fp8, params.temperature)
        } else if params.temperature > 0.0 {
            format!("K=0 {prec} T={:.2}", params.temperature)
        } else {
            format!("K=0 {prec} greedy")
        };
        self.live
            .begin_request(prompt_ids.len() as u64, &method_label, "");
        self.live.prefill_progress(0);
        let res = self.run_generate_inner(
            prompt_ids,
            &images,
            params,
            &mut budget,
            &is_eos,
            &is_cancelled,
            &mut watched,
        );
        let res = match (res, ins_rt::end_request_on(self, tap_lane)) {
            (Ok(r), Err(e)) => Err(e).map(|()| r),
            (r, _) => r,
        };
        // a request the breaker ended fails with its reason; a failure it did not cause is
        // recorded as the guard's fault event
        let res = match (&breaker, res) {
            (Some(b), Ok(_)) if b.ended() => Err(b.why().unwrap_or_else(|| "circuit breaker".into())),
            (Some(b), Err(e)) if !b.ended() => {
                b.fault(&e);
                Err(e)
            }
            (_, r) => r,
        };
        self.breaker = None;
        self.live.end_request();
        if let Some(v) = self.vision.as_mut() {
            v.req = None;
        }
        if res.is_err() || self.is_poisoned() {
            // never leave a launch queued behind an error return; a drain that fails marks the
            // device undrained (`HpuDevice::sync_stream`), which poisons this engine
            let drain = self.dev.sync_all();
            if self.is_poisoned() {
                self.preserve_pinned_for_teardown();
            }
            return match (res, drain) {
                (Err(e), Err(se)) => Err(format!("{e}; stream drain failed ({se})")),
                (Ok(_), Err(se)) => Err(format!("stream drain failed ({se})")),
                (Err(e), Ok(())) => Err(e),
                (Ok(_), Ok(())) => {
                    Err("Gemma 4 engine is poisoned after an unconfirmed stream drain".into())
                }
            };
        }
        res
    }

    /// Prefills `prompt_ids` (and any `images`/audio clips) into the active lane's KV/rings
    /// and produces the first generated token + final-norm address. Drains device streams on error
    /// before returning so callers can release shared prefill/staging buffers safely.
    pub(super) fn prefill_only(
        &mut self,
        prompt_ids: &[i32],
        images: &[(MediaItem, u64)],
        params: &GenParams,
        is_cancelled: &impl Fn() -> bool,
    ) -> Result<G4PrefillOut, String> {
        let res = self.prefill_only_inner(prompt_ids, images, params, is_cancelled);
        if res.is_err() {
            let _ = self.dev.sync_all();
        }
        res
    }

    fn prefill_only_inner(
        &mut self,
        prompt_ids: &[i32],
        images: &[(MediaItem, u64)],
        params: &GenParams,
        is_cancelled: &impl Fn() -> bool,
    ) -> Result<G4PrefillOut, String> {
        let mut st = self.prefill_begin(Instant::now());
        if !images.is_empty() && !self.prefill_media(&mut st, prompt_ids, images, is_cancelled)? {
            return Ok(G4PrefillOut::Cancelled {
                ttft_ms: st.t_prefill.elapsed().as_secs_f64() * 1000.0,
            });
        }
        while st.tiles_left(prompt_ids.len()) > 0 {
            if is_cancelled() {
                return Ok(G4PrefillOut::Cancelled {
                    ttft_ms: st.t_prefill.elapsed().as_secs_f64() * 1000.0,
                });
            }
            self.prefill_run_tile(&mut st, prompt_ids)?;
        }
        self.prefill_readout(&mut st, prompt_ids, params)
    }

    /// Starts a prefill whose time to first token counts from `t_prefill`. Nothing is launched.
    pub(super) fn prefill_begin(&self, t_prefill: Instant) -> G4Prefill {
        G4Prefill {
            pos: 0,
            last_tile: 0,
            last_rows: 0,
            last_out: None,
            recipe_ms: 0.0,
            t_prefill,
            tile: self.prefill_tile,
        }
    }

    /// The images and audio clips of a prompt, then the whole prompt through the media path.
    /// `Ok(false)`: the request was cancelled first.
    pub(super) fn prefill_media(
        &mut self,
        st: &mut G4Prefill,
        prompt_ids: &[i32],
        images: &[(MediaItem, u64)],
        is_cancelled: &impl Fn() -> bool,
    ) -> Result<bool, String> {
        let _media = crate::live_report::busy("encoding image or audio prompt");
        for (item, col) in images {
            match item {
                MediaItem::Image(im) => {
                    let v = self.vision.as_mut().expect("images are taken by the image path");
                    v.encode_at(&self.dev, self.dev.api(), &self.cache, &self.driver_version, im, *col)?;
                }
                MediaItem::Audio(clip) => {
                    let a = self.audio.as_mut().expect("clips are taken by the audio path");
                    a.encode_clip(&self.dev, self.dev.api(), &self.cache, &self.driver_version, clip, *col)?;
                }
            }
        }
        if let Some(r) = self.vision.as_ref().and_then(|v| v.last_report()) {
            st.recipe_ms += r.compile_ms;
        }
        if let Some(r) = self.audio.as_ref().and_then(|a| a.last_report()) {
            st.recipe_ms += r.compile_ms;
        }
        drop(_media);
        match self.prefill_vis(prompt_ids, is_cancelled)? {
            Some((t, out, ms)) => {
                st.last_tile = t;
                st.last_rows = t;
                st.last_out = Some(out);
                st.recipe_ms += ms;
                st.pos = prompt_ids.len();
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// One prompt tile of `st`, synchronised: only the active lane's caches carry anything to
    /// the next tile. A steering rule armed at the prompt's boundary restarts the prompt from its
    /// first row (the tiles left grow back).
    pub(super) fn prefill_run_tile(&mut self, st: &mut G4Prefill, prompt_ids: &[i32]) -> Result<(), String> {
        let pos = st.pos;
        if pos >= prompt_ids.len() {
            return Err("internal: gemma4 prefill tile past the prompt".into());
        }
        let n_layers = self.dims.n_layers;
        // the last tile runs at a ladder width (its padded rows past the prompt's end are never
        // read: `units::text_tile_at`), except under calibration, whose statistics take every row
        // of a tile
        let (rows, t) = units::text_tile_at(
            pos as u64,
            (prompt_ids.len() - pos) as u64,
            self.prefill_tile,
            self.max_ctx,
            self.calib.is_none(),
        );
        let end_pos = pos as u64 + t;
        let nch = recipes::tile_chunks(end_pos, self.max_chunks);
        st.last_tile = t;
        st.last_rows = rows;
        // steering: one tile holds the row the rule is run on (the last, or the one before it)
        self.steer_tile(pos as u64, rows);

        let t_rec = Instant::now();
        self.ensure_pf(recipes::embed_recipe(false, t))?;
        for r in recipes::layer_recipes(&self.dims.kinds(), t, nch, false) {
            self.ensure_pf(r)?;
        }
        st.recipe_ms += t_rec.elapsed().as_secs_f64() * 1000.0;

        let tile_bytes = (t as usize) * 4;
        let ids = &prompt_ids[pos..pos + rows as usize];
        // (padded rows repeat the prompt's last id)
        let pad = ids[ids.len() - 1];
        for k in 0..t as usize {
            let id = ids.get(k).copied().unwrap_or(pad);
            self.stage_io.as_mut_slice()[k * 4..k * 4 + 4].copy_from_slice(&id.to_le_bytes());
        }
        self.dev
            .copy_h2d_pinned_sync(&self.stage_io, tile_bytes, self.pf_ids)
            .map_err(|e| format!("upload prefill ids: {e}"))?;
        self.write_i32_scalar(self.pf_cursor, pos as i32)?;

        {
            let mut pool = self.pf_scratch.clone();
            for name in GLOBAL_WEIGHTS {
                if let Some(&addr) = self.weights_addr.get(*name) {
                    pool.insert((*name).to_string(), addr);
                }
            }
            pool.insert("ids".into(), self.pf_ids);
            pool.insert("x0".into(), self.pf_x[0]);
            pool.insert("ple_out".into(), self.pf_ple);
            let r = &self.embed_recipes[&t];
            let bind = select_exact_bindings(r, &pool)?;
            r.launch_checked(&self.dev, &bind)
                .map_err(|e| format!("launch embed T={t}: {e}"))?;
        }
        for l in 0..n_layers {
            if self.launch_prefill_layer_steered(l, t, nch)? == steer_rt::Boundary::Again {
                // steering: the rule armed at the boundary of a prompt of several tiles. The
                // prompt is prefilled again from its first row with the dose (the earlier tiles
                // ran without it), so every position is projected.
                self.sync_compute("prefill tile")?;
                ins_rt::prefill_restart(self);
                st.pos = 0;
                return Ok(());
            }
            if self.calib.is_some() {
                self.sync_compute("calibration layer")?;
                let mut cal = self.calib.take().expect("checked");
                let res = crate::engine::gemma4_fp8::calibrate_g4_layer(
                    &mut cal,
                    &self.dev,
                    &self.dims,
                    &self.pf_scratch,
                    l,
                    t,
                );
                self.calib = Some(cal);
                res?;
            }
        }
        spec::prefill_tile_hook(self, pos as u64, t)?;
        self.sync_compute("prefill tile")?;
        st.pos += rows as usize;
        ins_rt::prefill_rows(self, st.pos as u64);
        let (d, lmax) = (&self.dims, self.max_ctx);
        self.live.prefill_tile(
            st.pos as u64,
            readout::prefill_tile_launches(d),
            readout::tile_key(t, nch),
            || readout::prefill_tile(d, lmax, t, nch),
        );
        Ok(())
    }

    /// After the prompt's last tile, in the same slice (the final norm reads that tile's
    /// buffers): the final norm, then the readout of the prompt's last row: the first generated
    /// token and the address of its final-norm row.
    pub(super) fn prefill_readout(
        &mut self,
        st: &mut G4Prefill,
        prompt_ids: &[i32],
        params: &GenParams,
    ) -> Result<G4PrefillOut, String> {
        if st.pos < prompt_ids.len() || st.last_tile == 0 {
            return Err("internal: gemma4 prefill readout before the prompt's last tile".into());
        }
        let n_layers = self.dims.n_layers;
        let hid = self.dims.hid;
        let last_tile = st.last_tile;
        let t_rec = Instant::now();
        self.ensure_final(last_tile)?;
        st.recipe_ms += t_rec.elapsed().as_secs_f64() * 1000.0;
        {
            let mut pool = self.pf_scratch.clone();
            pool.insert(
                "x_in".into(),
                st.last_out.unwrap_or_else(|| self.prefill_io(n_layers - 1).1),
            );
            pool.insert("w_final".into(), self.weights_addr["w_final"]);
            pool.insert("h_final".into(), self.pf_hfin);
            let r = &self.final_recipes[&last_tile];
            let bind = select_exact_bindings(r, &pool)?;
            r.launch_checked(&self.dev, &bind)
                .map_err(|e| format!("launch final norm T={last_tile}: {e}"))?;
        }
        // the head reads the prompt's last row, not a padded one
        let h_addr = self.pf_hfin + (st.last_rows - 1) * hid * 2;
        // (a host-picked request reads its row back and picks on the host: `run_generate_inner`)
        let sampled_card = params.temperature > 0.0 && self.samp_ready && !params.host_picked();
        if sampled_card {
            self.begin_samp_request(params, prompt_ids.len())?;
            st.recipe_ms += self.ensure_head_samp()?;
        }
        {
            let mut pool = self.pf_scratch.clone();
            pool.insert("h_in".into(), h_addr);
            pool.insert("embed_table".into(), self.weights_addr["embed_table"]);
            if sampled_card {
                for (name, _) in crate::engine::sampler::sampler_param_specs() {
                    pool.insert(name.to_string(), self.step_act_addr[name]);
                }
                let r = self.head_samp.as_ref().expect("head_samp prepared");
                let bind = select_exact_bindings(r, &pool)?;
                r.launch_checked(&self.dev, &bind)
                    .map_err(|e| format!("launch sampled head: {e}"))?;
            } else {
                let bind = select_exact_bindings(&self.head, &pool)?;
                self.head
                    .launch_checked(&self.dev, &bind)
                    .map_err(|e| format!("launch head: {e}"))?;
            }
        }
        self.sync_compute("prefill readout")?;
        self.dump_prefill_logits()?;
        ins_rt::prefill_rows(self, prompt_ids.len() as u64);
        let first_tok = if params.temperature > 0.0 && !sampled_card && !params.host_picked() {
            self.sample_from_logits(
                self.pf_scratch["logits"],
                params,
                (prompt_ids.len() - 1) as u32,
            )?
        } else {
            let tok = self.read_i32_scalar(self.pf_scratch["tokens"])?;
            if sampled_card && params.sample_check {
                let host = self.sample_from_logits(
                    self.pf_scratch["logits"],
                    params,
                    (prompt_ids.len() - 1) as u32,
                )?;
                self.samp_check_rows += 1;
                if host != tok {
                    self.samp_check_bad += 1;
                }
            }
            tok
        };
        let ttft_ms = st.t_prefill.elapsed().as_secs_f64() * 1000.0;
        let recipe_ms = st.recipe_ms;
        let prefill_tok_s = (prompt_ids.len() as f64) / ((ttft_ms - recipe_ms).max(1e-6) / 1000.0);
        if self.verbose {
            eprintln!(
                "[gaudium] gemma4 prefill: {} tok, {} tiles of <= {} rows, {:.1} ms to first token of which {:.1} ms first-use recipe compile/load (excluded from the prefill rate: {:.1} tok/s)",
                prompt_ids.len(),
                prompt_ids.len().div_ceil(self.prefill_tile as usize),
                self.prefill_tile,
                ttft_ms,
                recipe_ms,
                prefill_tok_s
            );
        }
        Ok(G4PrefillOut::Done {
            first_tok,
            h_addr,
            ttft_ms,
            prefill_tok_s,
        })
    }

    fn run_generate_inner(
        &mut self,
        prompt_ids: &[i32],
        images: &[(MediaItem, u64)],
        params: &GenParams,
        budget: &mut SequenceBudget,
        is_eos: &impl Fn(i32) -> bool,
        is_cancelled: &impl Fn() -> bool,
        on_token: &mut impl FnMut(i32),
    ) -> Result<GenReport, String> {
        let mut generated = Vec::with_capacity(budget.max_new() as usize);
        let mut stopped_by_eos = false;
        let mut stopped_by_cancel = false;
        self.samp_check_rows = 0;
        self.samp_check_bad = 0;
        let cancelled_report = |ttft_ms: f64| GenReport {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: Vec::new(),
            ttft_ms,
            prefill_tok_s: 0.0,
            decode_ms: 0.0,
            decode_tok_s: 0.0,
            ms_per_step: 0.0,
            stopped_by_eos: false,
            stopped_by_cancel: true,
            ..GenReport::default()
        };

        let (first_tok, h_addr, ttft_ms, prefill_tok_s) =
            match self.prefill_only(prompt_ids, images, params, is_cancelled)? {
                G4PrefillOut::Cancelled { ttft_ms } => return Ok(cancelled_report(ttft_ms)),
                G4PrefillOut::Done {
                    first_tok,
                    h_addr,
                    ttft_ms,
                    prefill_tok_s,
                } => (first_tok, h_addr, ttft_ms, prefill_tok_s),
            };

        // penalties, logit_bias, a grammar: the host picks every token from the row it reads
        // back, with the request's ledger, at K=0 (no drafter, no enqueue-ahead, no on-card
        // sampler)
        let mut reader = params.host_picked().then(|| {
            crate::engine::host_pick::Picker::begin(params, prompt_ids.len())
        });
        let first_tok = match reader.as_mut() {
            Some(r) => {
                let pos = (prompt_ids.len() - 1) as u32;
                let mut row = self.read_logits_row(self.pf_scratch["logits"], pos)?;
                r.pick(params, &mut row, u64::from(pos))?
            }
            None => first_tok,
        };
        // teacher forcing: the forced token replaces the engine's (greedy only:
        // `teacher_force::check_forced_tokens`)
        let mut forcing = crate::engine::teacher_force::Forcing::default();
        let first_tok = self.apply_force(params, 0, first_tok, self.pf_scratch["logits"], &mut forcing)?;
        if budget.remaining() > 0 && !is_cancelled() {
            self.push_logprob(self.pf_scratch["logits"], params, first_tok)?;
            budget.record_emitted(1);
            generated.push(first_tok);
            self.live.first_token(Some(ttft_ms), 1);
            on_token(first_tok);
            if params.stop_on_eos && is_eos(first_tok) {
                stopped_by_eos = true;
            }
        } else if is_cancelled() {
            stopped_by_cancel = true;
        }

        // ---- DECODE, speculative: an engine loaded with a drafter ----
        if crate::verified::spec_request_runs_drafter(
            self.specrt.is_some() && self.spec_on,
            // logprobs: read in the plain loop, which synchronises on every row
            params.non_speculative || params.logprobs.is_some() || reader.is_some(),
        ) && crate::circuit_breaker::fast_paths_kept()
            // (a circuit breaker with nudges keeps its requests in the plain loop, and teacher
            // forcing its requests too: the forced token replaces the engine's after every step)
            && params.force_tokens.is_none()
            && !stopped_by_eos
            && !stopped_by_cancel
            && !generated.is_empty()
            && budget.remaining() > 0
        {
            let method = self
                .specrt
                .as_ref()
                .map(|rt| rt.method_label(self.dims.fp8, params.temperature))
                .unwrap_or_default();
            let out = if params.temperature > 0.0 {
                spec::decode_sampled(
                    self,
                    prompt_ids.len(),
                    h_addr,
                    params,
                    budget,
                    is_eos,
                    is_cancelled,
                    on_token,
                    &mut generated,
                )?
            } else {
                spec::decode(
                    self,
                    prompt_ids.len(),
                    h_addr,
                    params,
                    budget,
                    is_eos,
                    is_cancelled,
                    on_token,
                    &mut generated,
                )?
            };
            let launches = out.stats.launches;
            return Ok(GenReport {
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
                ..GenReport::default()
            });
        }

        // ---- DECODE, enqueue-ahead: greedy or on-card sampled steps the card picks itself,
        // with no host turn between steps (`verified/step_ahead.bend`, the Qwen loop's laws) ----
        let sampled = params.temperature > 0.0;
        let sampled_card = sampled && self.samp_ready && reader.is_none();
        let ahead = self.calib.is_none()
            && reader.is_none()
            // (a circuit breaker with nudges keeps its requests in the plain loop)
            && crate::circuit_breaker::fast_paths_kept()
            && !stopped_by_eos
            && !stopped_by_cancel
            && !generated.is_empty()
            && budget.remaining() > 0
            && step_ahead_allowed_for(
                self.step_k0_pipeline,
                sampled,
                self.samp_ready,
                params.force_tokens.is_some(),
                params.k0_plain || params.logprobs.is_some(),
                params.sample_check,
            );
        if ahead {
            let (steps, decode_ms, eos_a, cancel_a) = self.decode_ahead(
                prompt_ids.len(),
                params,
                budget,
                is_eos,
                is_cancelled,
                on_token,
                &mut generated,
                first_tok,
                sampled_card,
            )?;
            // one token per launch
            let rates = graph_shared::step_rates(steps as u64, steps as u64, decode_ms);
            return Ok(GenReport {
                prompt_tokens: prompt_ids.len(),
                generated_tokens: generated,
                ttft_ms,
                prefill_tok_s,
                decode_ms,
                decode_tok_s: rates.decode_tok_s,
                ms_per_step: rates.ms_per_step,
                stopped_by_eos: eos_a,
                stopped_by_cancel: cancel_a,
                launches: steps as u64,
                tokens_per_launch: rates.tokens_per_launch,
                method: if sampled {
                    format!("K=0 {} T={:.2}", self.precision_label(), params.temperature)
                } else {
                    format!("K=0 {} greedy", self.precision_label())
                },
                sample_check_rows: self.samp_check_rows,
                sample_check_mismatches: self.samp_check_bad,
                ..GenReport::default()
            });
        }

        // ---- DECODE: one monolithic launch per token ----
        let step_ids = *self.step_act_addr.get("ids").ok_or("missing step 'ids'")?;
        let step_cursor = *self
            .step_act_addr
            .get("cursor")
            .ok_or("missing step 'cursor'")?;
        let step_tokens = *self
            .step_act_addr
            .get("tokens")
            .ok_or("missing step 'tokens'")?;
        let step_logits = *self
            .step_act_addr
            .get("logits")
            .ok_or("missing step 'logits'")?;

        // a bucket compiled on first use is not decode time: build the first one before the clock
        let mut bucket = step_bucket(
            (prompt_ids.len() as u64 + 1).div_ceil(G4_CHUNK),
            self.max_chunks,
        );
        if !stopped_by_eos && !stopped_by_cancel && budget.remaining() > 0 {
            self.ensure_step_mode(bucket, sampled_card)?;
        }

        let t_decode = Instant::now();
        let mut compile_ms = 0.0f64;
        let mut cur_tok = first_tok;
        let mut decode_steps = 0usize;
        while !stopped_by_eos && !stopped_by_cancel && budget.remaining() > 0 {
            if is_cancelled() {
                stopped_by_cancel = true;
                break;
            }
            // steering: a changed live control lands here, between two launches
            if self.steer_changed() {
                self.steer_apply_change()?;
            }
            let cursor_val = (prompt_ids.len() + decode_steps) as u64;
            let need = step_bucket((cursor_val + 1).div_ceil(G4_CHUNK), self.max_chunks);
            if need != bucket {
                let t0 = Instant::now();
                self.ensure_step_mode(need, sampled_card)?;
                compile_ms += t0.elapsed().as_secs_f64() * 1000.0;
                bucket = need;
            }

            let buf = self.stage_io.as_mut_slice();
            buf[0..4].copy_from_slice(&cur_tok.to_le_bytes());
            buf[64..68].copy_from_slice(&(cursor_val as i32).to_le_bytes());
            self.dev
                .copy_h2d_pinned_batch_sync(
                    &self.stage_io,
                    &[(0, 4, step_ids), (64, 4, step_cursor)],
                )
                .map_err(|e| format!("write step inputs H2D: {e}"))?;

            // step taps: one launch at a time, the first pair of buffers in turn
            let tl = ins_rt::launch(self, false, decode_steps & 1);
            let (recipe, prepared) = self.step_launch(sampled_card, bucket, 0, tl.slot);
            // [readout hook] the launch mark, with the step's byte model
            self.live.launch_begin_with(bucket, || {
                readout::decode_step(&self.dims, self.max_ctx, bucket)
            });
            recipe.launch_prepared(&self.dev, prepared).map_err(|e| {
                format!("launch decode step {decode_steps} (cursor={cursor_val}): {e}")
            })?;
            self.live.launch_submitted();
            self.sync_compute("decode step")?;

            // after a circuit breaker's nudge the host samples the row, hotter (not with the
            // on-card sampler, whose parameters are on the card)
            let nudges = self.breaker.as_ref().map_or(0, |b| b.nudges());
            let next_tok = if let Some(r) = reader.as_mut() {
                // (the request's own pick, before a circuit breaker's nudge)
                let mut row = self.read_logits_row(step_logits, cursor_val as u32)?;
                r.pick(params, &mut row, cursor_val)?
            } else if nudges > 0 && !sampled_card {
                let mut p = params.clone();
                p.temperature = crate::circuit_breaker::nudged(p.temperature, p.penalties.repetition, nudges).0;
                self.sample_from_logits(step_logits, &p, cursor_val as u32)?
            } else if sampled && !sampled_card {
                self.sample_from_logits(step_logits, params, cursor_val as u32)?
            } else {
                let tok = self.read_i32_scalar(step_tokens)?;
                if sampled_card && params.sample_check {
                    let host = self.sample_from_logits(step_logits, params, cursor_val as u32)?;
                    self.samp_check_rows += 1;
                    if host != tok {
                        self.samp_check_bad += 1;
                    }
                }
                tok
            };
            let next_tok = self.apply_force(params, decode_steps + 1, next_tok, step_logits, &mut forcing)?;
            ins_rt::step(self, ins_rt::Path::K0, tl, 1, cursor_val, cur_tok, &[next_tok], 1)?;
            self.push_logprob(step_logits, params, next_tok)?;

            decode_steps += 1;
            budget.record_emitted(1);
            generated.push(next_tok);
            self.live.step(1, 0, 0);
            on_token(next_tok);
            cur_tok = next_tok;
            if params.stop_on_eos && is_eos(next_tok) {
                stopped_by_eos = true;
            }
        }

        let decode_ms = (t_decode.elapsed().as_secs_f64() * 1000.0 - compile_ms).max(0.0);
        // one token per launch
        let rates = graph_shared::step_rates(decode_steps as u64, decode_steps as u64, decode_ms);

        Ok(GenReport {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated,
            forks: forcing.forks,
            teacher_nll_sum: forcing.nll_sum,
            teacher_nll_count: forcing.nll_count,
            ttft_ms,
            prefill_tok_s,
            decode_ms,
            decode_tok_s: rates.decode_tok_s,
            ms_per_step: rates.ms_per_step,
            stopped_by_eos,
            stopped_by_cancel,
            launches: decode_steps as u64,
            tokens_per_launch: rates.tokens_per_launch,
            method: if params.temperature > 0.0 {
                format!("K=0 {} T={:.2}", self.precision_label(), params.temperature)
            } else {
                format!("K=0 {} greedy", self.precision_label())
            },
            sample_check_rows: self.samp_check_rows,
            sample_check_mismatches: self.samp_check_bad,
            ..GenReport::default()
        })
    }
}

/// The poison rule of the Gemma 4 engine, as Inkling 2's and Qwen4's: once a stream drain fails
/// (the sticky undrained flag) or the staging buffer was abandoned, it stays poisoned.
// TODO(rusty-bends-overhaul): poisoned(u, e) == u || e; and the flag never clears (sticky).
fn g4_poisoned(undrained: bool, stage_abandoned: bool) -> bool {
    undrained || stage_abandoned
}

impl Drop for Gemma4Engine {
    fn drop(&mut self) {
        // the recipes and buffers drop before `dev`: drain first, and keep the pinned host buffers
        // mapped when the drain cannot be confirmed (`AGENTS.md` card safety 6)
        let sync_ok = self.dev.sync_all().is_ok();
        if !sync_ok || self.is_poisoned() {
            self.dev.mark_undrained();
            eprintln!(
                "[gaudium] warning: Gemma4Engine dropping with unconfirmed stream drain; preserving HBM allocations and pinned host buffers until device teardown"
            );
            self.preserve_pinned_for_teardown();
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn poison_follows_a_failed_drain_or_an_abandoned_stage() {
        assert!(!g4_poisoned(false, false));
        assert!(g4_poisoned(true, false));
        assert!(g4_poisoned(false, true));
        assert!(g4_poisoned(true, true));
    }

    /// Every single-lane graph that writes a K/V cache or ring keeps it from the compiler's
    /// persistent-output reuse, in BF16 as in FP8 (#198).
    #[test]
    fn single_lane_graphs_keep_the_caches_they_write() {
        let d = G4Dims::from_spec(&e2b(), 256, G4NormMode::Row).unwrap();
        let step = build_step_graph(&d, 8192, 2, &[]);
        assert!(crate::engine::qwen3::spec::dspine::tests::assert_partial_caches_kept(&step) > 0);
        assert!(step.persistent_reuse_off());
        let samp = build_step_samp_graph(&d, 8192, 2, &[]);
        assert!(crate::engine::qwen3::spec::dspine::tests::assert_partial_caches_kept(&samp) > 0);
        for kind in d.kinds() {
            let gb = build_layer_graph(&d, kind, 256, 8192, 2, &[]);
            crate::engine::qwen3::spec::dspine::tests::assert_partial_caches_kept(&gb);
        }
    }

    #[test]
    fn the_tiles_left_of_a_prefill_follow_its_rows_and_a_steering_restart() {
        assert_eq!(g4_tiles_left(0, 0, 256), 0);
        assert_eq!(g4_tiles_left(1, 0, 256), 1);
        assert_eq!(g4_tiles_left(513, 0, 256), 3);
        assert_eq!(g4_tiles_left(513, 256, 256), 2);
        assert_eq!(g4_tiles_left(513, 512, 256), 1);
        assert_eq!(g4_tiles_left(513, 513, 256), 0, "every row is in");
        // a restart puts the rows done back to 0: the whole prompt's tiles again
        assert_eq!(g4_tiles_left(513, 0, 256), 3);
        assert_eq!(g4_tiles_left(10, 0, 0), 0);
    }

    fn spec_json(extra_tc: &str, layers: usize, global_every: usize) -> String {
        let types: Vec<&str> = (0..layers)
            .map(|l| {
                if (l + 1) % global_every == 0 {
                    "\"full_attention\""
                } else {
                    "\"sliding_attention\""
                }
            })
            .collect();
        format!(
            r#"{{
              "architectures": ["Gemma4ForConditionalGeneration"],
              "model_type": "gemma4",
              "tie_word_embeddings": true,
              "eos_token_id": [1, 106],
              "text_config": {{
                "model_type": "gemma4_text",
                "vocab_size": 262144, "num_hidden_layers": {layers},
                "head_dim": 256, "global_head_dim": 512, "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-06,
                "layer_types": [{}],
                "rope_parameters": {{
                    "sliding_attention": {{"rope_theta": 10000.0, "rope_type": "default"}},
                    "full_attention": {{"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}}
                }},
                {extra_tc}
              }}
            }}"#,
            types.join(", ")
        )
    }

    pub(crate) fn e2b() -> ModelSpec {
        let tc = r#""hidden_size": 1536, "intermediate_size": 6144, "num_attention_heads": 8,
            "num_key_value_heads": 1, "num_global_key_value_heads": null, "sliding_window": 512,
            "attention_k_eq_v": false, "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 20,
            "use_double_wide_mlp": true"#;
        ModelSpec::from_config_json(&spec_json(tc, 35, 5)).unwrap()
    }

    pub(crate) fn e4b() -> ModelSpec {
        let tc = r#""hidden_size": 2560, "intermediate_size": 10240, "num_attention_heads": 8,
            "num_key_value_heads": 2, "num_global_key_value_heads": null, "sliding_window": 512,
            "attention_k_eq_v": false, "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 18,
            "use_double_wide_mlp": false"#;
        ModelSpec::from_config_json(&spec_json(tc, 42, 6)).unwrap()
    }

    pub(crate) fn b12() -> ModelSpec {
        let tc = r#""hidden_size": 3840, "intermediate_size": 15360, "num_attention_heads": 16,
            "num_key_value_heads": 8, "num_global_key_value_heads": 1, "sliding_window": 1024,
            "attention_k_eq_v": true, "hidden_size_per_layer_input": 0,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 0,
            "use_double_wide_mlp": false"#;
        ModelSpec::from_config_json(&spec_json(tc, 48, 6)).unwrap()
    }

    pub(crate) fn b31() -> ModelSpec {
        ModelSpec::from_config_json(&b31_config()).unwrap()
    }

    /// The config.json of [`b31`].
    pub(crate) fn b31_config() -> String {
        let tc = r#""hidden_size": 5376, "intermediate_size": 21504, "num_attention_heads": 32,
            "num_key_value_heads": 16, "num_global_key_value_heads": 4, "sliding_window": 1024,
            "attention_k_eq_v": true, "hidden_size_per_layer_input": 0,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 0,
            "use_double_wide_mlp": false"#;
        spec_json(tc, 60, 6)
    }

    #[test]
    fn the_plan_covers_what_the_arena_takes() {
        use crate::verified::g4v_add_part;
        // two 257-byte buffers: the second starts on the next step, so with today's 256-byte
        // step the arena needs 769 bytes, which an unaligned count (514) would miss
        let plan = g4v_add_part(g4v_add_part(0, 257), 257);
        let mut a = HbmArena::new(0, plan);
        arena_take(&mut a, 257).unwrap();
        assert_eq!(arena_take(&mut a, 257).unwrap(), 2 * g4v_arena_step());
        assert_eq!(a.used(), 769);
        // sequences of sizes around the step, empty buffers included: an arena of exactly the
        // plan's bytes holds every buffer of the plan
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..200 {
            let sizes: Vec<u64> = (0..1 + round % 17)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let s = g4v_arena_step();
                    match (seed >> 60) % 4 {
                        0 => (seed >> 20) % 4,
                        1 => s - 2 + (seed >> 20) % 4,
                        2 => (seed >> 20) % (8 * s),
                        _ => (seed >> 20) % (1 << 22),
                    }
                })
                .collect();
            let plan = sizes.iter().fold(0, |t, &b| g4v_add_part(t, b));
            let mut a = HbmArena::new(0, plan);
            for &b in &sizes {
                arena_take(&mut a, b).unwrap_or_else(|e| panic!("{sizes:?}: {e}"));
            }
            assert!(a.used() <= plan);
        }
    }

    #[test]
    fn dims_of_the_small_and_the_large_size() {
        let s = e2b();
        s.validate().unwrap();
        let d = G4Dims::from_spec(&s, 256, G4NormMode::Tile).unwrap();
        assert_eq!(d.ring, 1024); // window 512 + a 256-row tile
        assert_eq!(d.first_shared, 15);
        assert_eq!((d.src_s, d.src_g), (Some(13), Some(14)));
        assert_eq!(d.kv_source(3), 3);
        assert_eq!(d.kv_source(20), 13);
        assert_eq!(d.kv_source(34), 14);
        assert_eq!(d.layer_inter(14), 6144);
        assert_eq!(d.layer_inter(15), 12288);
        assert_eq!((d.s_pairs, d.g_pairs), (128, 64));
        assert_eq!(d.heads(true), (1, 512));
        assert_eq!(d.kinds().len(), 4);

        let b = b31();
        b.validate().unwrap();
        let d = G4Dims::from_spec(&b, 256, G4NormMode::Vendor).unwrap();
        assert_eq!(d.ring, 2048);
        assert_eq!(d.first_shared, 60);
        assert!(d.keqv);
        assert_eq!(d.kinds(), vec![G4LayerKind::Sliding, G4LayerKind::Global]);
        // a pass too wide for the ring kernel is refused with the numbers
        assert!(G4Dims::from_spec(&b, 4096, G4NormMode::Vendor).is_err());
    }


    #[test]
    fn sampled_head_and_step_graphs_match_plan_tensors() {
        let s = e2b();
        let d = G4Dims::from_spec(&s, 256, G4NormMode::Row).unwrap();
        let p = G4Plan::build(&d, 4096, 1, 256, None, None, None);
        // every sampler parameter tensor is planned in step_acts
        for (name, _) in crate::engine::sampler::sampler_param_specs() {
            assert!(p.step_acts.contains_key(name), "missing planned tensor {name}");
        }
        let head = build_head_samp_graph(&d, &[]);
        let h_names: std::collections::BTreeSet<String> = head
            .persistent_tensor_specs()
            .into_iter()
            .map(|(n, _, _, _)| n)
            .collect();
        for name in [
            "h_in",
            "embed_table",
            "logits",
            "tokens",
            crate::engine::sampler::SAMP_F,
            crate::engine::sampler::SAMP_I,
            crate::engine::sampler::SAMP_RSEL,
            crate::engine::sampler::SAMP_POS0,
        ] {
            assert!(h_names.contains(name), "shead missing {name}");
        }
        let step = build_step_samp_graph(&d, 4096, 1, &[]);
        let s_names: std::collections::BTreeSet<String> = step
            .persistent_tensor_specs()
            .into_iter()
            .map(|(n, _, _, _)| n)
            .collect();
        for name in [
            "ids",
            "cursor",
            "logits",
            "tokens",
            crate::engine::sampler::SAMP_F,
            crate::engine::sampler::SAMP_I,
            crate::engine::sampler::SAMP_RSEL,
        ] {
            assert!(s_names.contains(name), "sstep missing {name}");
        }
        // step uses `cursor` as SamplerAt.base, never `samp_pos0`
        assert!(!s_names.contains(crate::engine::sampler::SAMP_POS0));
        // every persistent tensor of sstep is accounted for in G4Plan
        for (name, _, _, _) in step.persistent_tensor_specs() {
            let planned = p.weights.contains_key(&name)
                || p.kv.contains_key(&name)
                || p.rings.contains_key(&name)
                || p.step_acts.contains_key(&name);
            assert!(planned, "sstep tensor '{name}' missing from G4Plan");
        }
    }

    #[test]
    fn step_bucket_ladder_covers_every_chunk_count() {
        assert_eq!(step_bucket(1, 64), 1);
        assert_eq!(step_bucket(2, 64), 2);
        assert_eq!(step_bucket(3, 64), 3);
        assert_eq!(step_bucket(5, 64), 6);
        assert_eq!(step_bucket(7, 64), 8);
        assert_eq!(step_bucket(9, 64), 12);
        assert_eq!(step_bucket(33, 64), 48);
        assert_eq!(step_bucket(49, 64), 64);
        assert_eq!(step_bucket(64, 64), 64);
        assert_eq!(step_bucket(5, 5), 5);
        for max in [1u64, 2, 4, 8, 32, 64] {
            let mut prev = 0;
            for need in 1..=max {
                let b = step_bucket(need, max);
                assert!(b >= need && b <= max && b >= prev);
                prev = b;
            }
        }
    }

    #[test]
    fn step_graph_of_the_small_size_shares_keys_and_carries_per_layer_inputs() {
        let s = e2b();
        let d = G4Dims::from_spec(&s, 256, G4NormMode::Tile).unwrap();
        let step = build_step_graph(&d, 4096, 1, &[]);
        let specs = step.persistent_tensor_specs();
        let names: Vec<&str> = specs.iter().map(|t| t.0.as_str()).collect();
        // 15 layers with keys: 12 sliding rings + 3 global caches, K and V each
        assert_eq!(names.iter().filter(|n| n.ends_with("ring")).count(), 24);
        assert_eq!(names.iter().filter(|n| n.ends_with("cache")).count(), 6);
        assert!(!names.contains(&"L20_W_k"));
        assert!(names.contains(&"L20_W_pg") && names.contains(&"ple_table"));
        // a layer without keys has the doubled MLP
        let gate = |l: usize| {
            specs
                .iter()
                .find(|t| t.0 == format!("L{l}_W_gate"))
                .unwrap()
                .2
                .clone()
        };
        assert_eq!(gate(14), vec![1536, 6144]);
        assert_eq!(gate(15), vec![1536, 12288]);
        // every tensor has exactly one role
        for n in &names {
            assert!(!(is_weight_name(n) && is_kv_name(n)), "{n}");
        }
        assert_eq!(
            step.fingerprint("x"),
            build_step_graph(&d, 4096, 1, &[]).fingerprint("x")
        );
        assert_ne!(
            step.fingerprint("x"),
            build_step_graph(&d, 8192, 2, &[]).fingerprint("x")
        );
    }

    #[test]
    fn plan_of_the_large_size_matches_the_shapes() {
        let s = b31();
        let d = G4Dims::from_spec(&s, 256, G4NormMode::Vendor).unwrap();
        let p = G4Plan::build(&d, 4096, 1, 256, None, None, None);
        // 50 sliding layers: K and V rings of 16 heads x 256 x 2048 slots, BF16
        assert_eq!(p.rings.len(), 100);
        assert_eq!(p.ring_bytes(), 100 * 16 * 256 * 2048 * 2);
        // 10 global layers: K and V caches of 4 heads x 512 x 4096 rows
        assert_eq!(p.kv.len(), 20);
        assert_eq!(p.kv_bytes(), 20 * 4 * 512 * 4096 * 2);
        // k = v: no W_v on a global layer, one on a sliding layer
        assert!(!p.weights.contains_key("L5_W_v"));
        assert!(p.weights.contains_key("L4_W_v"));
        assert!(p.weights.contains_key("rope_sc") && p.weights.contains_key("rope_c"));
        // the prefill scratch holds no weight, K/V or driver-bound tensor
        for n in p.pf_scratch.keys() {
            assert!(
                !is_weight_name(n) && !is_kv_name(n) && !is_prefill_special(n),
                "{n}"
            );
        }
        // the full context: the global caches grow 64-fold, the rings do not
        let p64 = G4Plan::build(&d, 262_144, 64, 256, None, None, None);
        assert_eq!(p64.kv_bytes(), 64 * p.kv_bytes());
        assert_eq!(p64.ring_bytes(), p.ring_bytes());
        // generic layer recipes name every weight of their kind with the generic prefix
        let lg = build_layer_graph(&d, G4LayerKind::Global, 256, 4096, 1, &[]);
        let names: Vec<String> = lg
            .persistent_tensor_specs()
            .into_iter()
            .map(|t| t.0)
            .collect();
        assert!(names.contains(&"L_kcache".to_string()) && !names.contains(&"L_W_v".to_string()));
        assert_eq!(split_layer_name("L_W_qg"), Some((None, "W_qg")));
        assert_eq!(split_layer_name("L12_kring"), Some((Some(12), "kring")));
        assert_eq!(split_layer_name("logits"), None);
    }

    #[test]
    fn mem_report_covers_drafters_vision_and_audio() {
        use std::path::Path;
        // 1. E2B with Assistant drafter + Unified vision + audio encoder (Encoder)
        let s_e2b = e2b();
        let d_e2b = G4Dims::from_spec(&s_e2b, 64, G4NormMode::Tile).unwrap();
        let assist_cfg = spec::G4Assist::from_config_json(
            Path::new("/assist"),
            r#"{
                "architectures": ["Gemma4AssistantForCausalLM"],
                "backbone_hidden_size": 1536,
                "model_type": "gemma4_assistant",
                "use_ordered_embeddings": false,
                "text_config": {
                    "final_logit_softcapping": null,
                    "global_head_dim": 512, "head_dim": 256,
                    "hidden_activation": "gelu_pytorch_tanh",
                    "hidden_size": 512, "hidden_size_per_layer_input": 0,
                    "intermediate_size": 4096,
                    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    "num_attention_heads": 8,
                    "num_global_key_value_heads": null,
                    "num_hidden_layers": 4,
                    "num_key_value_heads": 1,
                    "num_kv_shared_layers": 4,
                    "sliding_window": 512,
                    "vocab_size": 262144
                }
            }"#,
        )
        .unwrap();
        let mut sc_assist = spec::G4SpecCfg::new(spec::G4Drafter::Assist(assist_cfg), &[4]).unwrap();
        sc_assist.tile = 64;
        let aud_cfg = r#"{"model_type":"gemma4","text_config":{"hidden_size":1536},
            "audio_config":{"model_type":"gemma4_audio","hidden_size":1024,"num_attention_heads":8,
            "num_hidden_layers":2,"attention_context_left":13,"attention_context_right":0,
            "conv_kernel_size":5,"output_proj_dims":1536,"subsampling_conv_channels":[128,32],
            "use_clipped_linears":true}}"#;
        let aud_geo = audio::run::G4aGeo {
            d: audio::G4aDims::from_config_json(aud_cfg, 128).unwrap(),
            budget: audio::AudioBudget::new(750, 750).unwrap(),
        };
        let unified_vis_cfg = r#"{
            "model_type": "gemma4",
            "image_token_id": 258880,
            "boi_token_id": 255999,
            "eoi_token_id": 258882,
            "vision_soft_tokens_per_image": 140,
            "text_config": {"hidden_size": 1536},
            "vision_config": {
                "model_type": "gemma4_unified_vision",
                "patch_size": 16,
                "pooling_kernel_size": 3,
                "model_patch_size": 48,
                "mm_embed_dim": 1536,
                "output_proj_dims": 1536,
                "mm_posemb_size": 2048
            }
        }"#;
        let d_uvis = vision::G4vDims::from_config_json(unified_vis_cfg).unwrap();
        let vs_uvis = vision::vision_spec(unified_vis_cfg, None, None).unwrap();
        let b_uvis = vision::soft_budget(&vs_uvis);
        let pad_uvis = crate::verified::g4v_pad_cols(true, b_uvis);
        let mut geo_uvis = vision::run::G4vGeo {
            max_n: crate::verified::g4v_recipe_rows(true, b_uvis, d_uvis.ppt()),
            budget: b_uvis,
            max_tokens: b_uvis,
            feat_cols: crate::verified::ikv_feat_cols(b_uvis, pad_uvis).unwrap(),
            pad_cols: pad_uvis,
            d: d_uvis,
            spec: vs_uvis,
        };
        geo_uvis
            .with_audio(aud_geo.budget.request_tokens, aud_geo.budget.pad_cols())
            .unwrap();
        let vl_e2b = units::VisLoad::new(geo_uvis, &s_e2b, &d_e2b, 64).unwrap();
        let p_e2b = G4Plan::build(
            &d_e2b,
            4096,
            1,
            64,
            Some(&sc_assist),
            Some(&vl_e2b),
            Some(&aud_geo),
        );
        let ws = MIN_SHARED_WORKSPACE_BYTES;
        let r_e2b = p_e2b.mem_report(
            ws,
            true,
            "gemma-4-E2B",
            &d_e2b,
            4096,
            64,
            Some(sc_assist.method_name()),
            Some(&vl_e2b.geo),
            Some(&aud_geo),
        );
        assert_eq!(r_e2b.total_bytes(), p_e2b.total(ws));
        assert!(r_e2b.unclassified().is_empty(), "{:?}", r_e2b.unclassified());
        assert!(r_e2b.part_bytes("drafter") > 0);
        assert!(r_e2b.part_bytes("verify") > 0);
        assert!(r_e2b.part_bytes("vision") > 0);
        assert!(r_e2b.part_bytes("audio") > 0);
        assert!(r_e2b.part_bytes("ple") > 0);
        assert!(r_e2b.part_bytes("prefill-scratch") > 0);

        // 2. 31B with DFlash block drafter + Raw audio encoder
        let s_31b = b31();
        let d_31b = G4Dims::from_spec(&s_31b, 64, G4NormMode::Vendor).unwrap();
        let df_cfg = spec::dflash::G4DFlash::from_config_json(
            Path::new("/dflash"),
            r#"{
                "architectures": ["DFlashDraftModel"],
                "hidden_size": 5376,
                "intermediate_size": 10752,
                "vocab_size": 262144,
                "num_hidden_layers": 2,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "hidden_act": "silu",
                "layer_types": ["sliding_attention", "full_attention"],
                "sliding_window": 1024,
                "rope_theta": 1000000.0,
                "dflash_config": {
                    "block_size": 8,
                    "mask_token_id": 4,
                    "target_layer_ids": [0, 5]
                }
            }"#,
        )
        .unwrap();
        let mut sc_df = spec::G4SpecCfg::new(spec::G4Drafter::DFlash(df_cfg), &[7]).unwrap();
        sc_df.tile = 64;
        let raw_aud_cfg = r#"{"text_config":{"hidden_size":5376},"audio_config":{"model_type":"gemma4_unified_audio","audio_embed_dim":640,"audio_samples_per_token":640,"output_proj_dims":640}}"#;
        let raw_aud = audio::run::G4aGeo {
            d: audio::G4aDims::raw_from_config_json(raw_aud_cfg, None).unwrap(),
            budget: audio::AudioBudget::new_raw(750).unwrap(),
        };
        let p_31b = G4Plan::build(&d_31b, 4096, 1, 64, Some(&sc_df), None, Some(&raw_aud));
        let r_31b = p_31b.mem_report(
            ws,
            true,
            "gemma-4-31B",
            &d_31b,
            4096,
            64,
            Some(sc_df.method_name()),
            None,
            Some(&raw_aud),
        );
        assert_eq!(r_31b.total_bytes(), p_31b.total(ws));
        assert!(r_31b.unclassified().is_empty(), "{:?}", r_31b.unclassified());
        assert!(r_31b.part_bytes("drafter") > 0);
        assert!(r_31b.part_bytes("kv-drafter") > 0);
        assert!(r_31b.part_bytes("rings-drafter") > 0);
        assert!(r_31b.part_bytes("audio") > 0);
        assert!(r_31b.part_bytes("prefill-scratch") > 0);

        // 3. 31B with Tower vision + bidirectional vision units (`unit_extra > 0`)
        let mut s_31b_vis = b31();
        if let Some(g4) = s_31b_vis.gemma4.as_mut() {
            g4.bidirectional_vision = true;
        }
        let tower_vis_cfg = r#"{
            "model_type": "gemma4",
            "image_token_id": 258880,
            "boi_token_id": 255999,
            "eoi_token_id": 258882,
            "vision_soft_tokens_per_image": 280,
            "text_config": {"hidden_size": 5376},
            "vision_config": {
                "model_type": "gemma4_vision",
                "hidden_size": 1152,
                "num_hidden_layers": 2,
                "num_attention_heads": 16,
                "head_dim": 72,
                "intermediate_size": 4304,
                "patch_size": 16,
                "pooling_kernel_size": 3,
                "position_embedding_size": 10240
            }
        }"#;
        let d_tvis = vision::G4vDims::from_config_json(tower_vis_cfg).unwrap();
        let vs_tvis = vision::vision_spec(tower_vis_cfg, None, None).unwrap();
        let b_tvis = vision::soft_budget(&vs_tvis);
        let pad_tvis = crate::verified::g4v_pad_cols(false, b_tvis);
        let geo_tvis = vision::run::G4vGeo {
            max_n: crate::verified::g4v_recipe_rows(false, b_tvis, d_tvis.ppt()),
            budget: b_tvis,
            max_tokens: b_tvis,
            feat_cols: crate::verified::ikv_feat_cols(b_tvis, pad_tvis).unwrap(),
            pad_cols: pad_tvis,
            d: d_tvis,
            spec: vs_tvis,
        };
        let vl_31b = units::VisLoad::new(geo_tvis, &s_31b_vis, &d_31b, 64).unwrap();
        assert!(vl_31b.unit_tiles > 1, "expected multi-tile bidirectional vision unit");
        let p_vis = G4Plan::build(&d_31b, 4096, 1, 64, None, Some(&vl_31b), None);
        assert!(p_vis.unit_extra > 0);
        let r_vis = p_vis.mem_report(
            ws,
            false,
            "gemma-4-31B-vis",
            &d_31b,
            4096,
            64,
            None,
            Some(&vl_31b.geo),
            None,
        );
        assert_eq!(r_vis.total_bytes(), p_vis.total(ws));
        assert!(r_vis.unclassified().is_empty(), "{:?}", r_vis.unclassified());
        assert!(r_vis.part_bytes("vision") > 0);
        assert!(r_vis.part_bytes("prefill-scratch") > 0);
    }
}
