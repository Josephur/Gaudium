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

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use crate::core::gemma4::Gemma4Rope;
use crate::engine::fp8_graph::{
    add_linear_fp8, add_linear_fp8_interm, is_fp8_aux_suffix, is_fp8_matrix,
};
use crate::engine::EngineConfig;
use crate::json::{parse_json, JsonValue};
use crate::kernels::KernelEnv;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::safetensors::SafetensorsStore;
#[cfg(test)]
use crate::synapse::device::HbmArena;
use crate::synapse::ffi::{SynDataType, SynapseApi};
use crate::synapse::graph::{CompiledRecipe, GraphBuilder, TensorId};
use crate::synapse::ops::{as_param_bytes, u32_params, TransposeParams};
use crate::synapse::recipe_cache::RecipeCache;
#[cfg(test)]
use crate::verified::{g4v_arena_step, g4v_take_bytes};
use crate::verified::{align_up, g4v_part_bytes, HbmCat};

use crate::engine::graph_shared::{self, mib};
pub use crate::engine::graph_shared::step_bucket;

#[path = "gemma4_spec.rs"]
pub mod spec;
// The family on Direct-SCAL: layout, programs and runtime without Synapse graphs.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod direct;
#[cfg(feature = "rapid-family")]
pub(crate) use direct::runtime::rapid;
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

/// Rows of one chunk of a global layer's K / V cache (the chunked softmax kernel's `C`).
pub const G4_CHUNK: u64 = 4096;
/// Largest prefill tile planned into the activation scratch.
pub const G4_MAX_PREFILL_TILE: u64 = 256;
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
    /// The token a row without one of its own (of an image or a clip) stands for in the per-layer
    /// inputs' table.
    pub pad: u32,
    /// Whether the rows of an image attend each other both ways in the sliding layers. Otherwise they
    /// attend backwards only, like text.
    pub image_blocks: bool,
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
    /// The sites whose matrices stay in BF16 beside them (`ModelSpec::bf16_sites`; Direct loads only).
    pub bf16_sites: std::collections::BTreeSet<String>,
    /// The global layers' K/V caches hold FP8 (Direct loads only).
    pub kv8: bool,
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
    /// Whether matrix `what` (`W_o`) of layer `l` is stored in FP8.
    pub(crate) fn fp8_matrix(&self, l: usize, what: &str) -> bool {
        self.fp8 && !crate::engine::fp8_graph::kept_in_bf16(&self.bf16_sites, &format!("L{l}_{what}"))
    }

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
            pad: u32::try_from(g4.pad_id).unwrap_or(0),
            image_blocks: g4.bidirectional_vision,
            first_shared,
            src_s,
            src_g,
            s_pairs,
            g_pairs,
            s_theta: g4.s_theta,
            g_theta: g4.g_theta,
            norm,
            fp8: spec.fp8_weights,
            bf16_sites: spec.bf16_sites.clone(),
            kv8: crate::verified::kv_is_fp8(spec.kv_dtype),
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

pub(super) use crate::engine::shared::drafts::dspine::split_groups;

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
#[cfg(test)]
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

/// Fills the recipe cache for `cfg` and prints its device memory plan WITHOUT opening the
/// card (graph compilation needs only an initialized SynapseAI): every recipe a load
/// compiles, and the ones it compiles on first use (`recipes::build_further`), for the
/// configuration and for `requests`. Safe to run while another process owns the card.
pub fn build_cache(cfg: &EngineConfig, requests: &[crate::engine::BuildRequest]) -> Result<(), String> {
    if cfg.no_cache {
        return Err("--build-cache writes the recipe cache: drop --no-cache".into());
    }
    let t_start = Instant::now();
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
        .ok_or("gemma4::build_cache: config.json is not a Gemma 4 model")?;
    let mut pcfg = cfg.clone();
    if cfg.precision == crate::engine::fp8_graph::WeightPrecision::Auto
        && cfg.fp8_act.is_some()
        && !cfg.fp8_calibrate
    {
        pcfg.precision = crate::engine::fp8_graph::WeightPrecision::Fp8;
    }
    let _act = crate::engine::fp8_pack::resolve_precision(&pcfg, &mut spec)?;
    let fp8 = spec.fp8_weights;
    if !cfg.live_patches.is_empty() && (fp8 || cfg.fp8_calibrate) {
        return Err("--allow-runtime-patch requires BF16 Gemma 4 inference".into());
    }

    let mut spec_cfg = match &cfg.spec {
        Some(sc) => Some(spec::G4SpecCfg::open(sc)?),
        None => None,
    };
    if let Some(own) = &mut spec_cfg {
        own.for_graph()?;
    }

    let (max_pos, _gen_eos) = read_model_limits(cfg);
    let max_ctx = align_up(cfg.max_ctx.max(G4_CHUNK), G4_CHUNK);
    if max_pos > 0 && max_ctx > max_pos {
        return Err(format!(
            "--max-ctx {max_ctx} exceeds the model's max_position_embeddings {max_pos}"
        ));
    }
    let max_chunks = max_ctx / G4_CHUNK;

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
    let _compile_session = graph_shared::compile_session(&api, true)?;
    let cache = graph_shared::recipe_cache(cfg, true);

    let mut vis_geo = if spec.has_vision && !cfg.fp8_calibrate {
        vision::run::G4vGeo::plan(cfg)?
    } else {
        None
    };
    let has_audio = spec.gemma4.as_ref().is_some_and(|g| g.has_audio);
    let aud_geo = if has_audio && !cfg.fp8_calibrate {
        audio::run::G4aGeo::plan(cfg)?
    } else {
        None
    };
    if let Some(a) = &aud_geo {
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
        _ => G4NormMode::Row,
    };

    let tap_model = ins_rt::tap_model(&G4Dims::from_spec(&spec, 1, norm)?);
    let tap_want = crate::engine::insight::want(
        &tap_model,
        max_ctx,
        n_lanes as u64,
        crate::engine::insight::Cores::all(),
        cfg.probes_file.as_deref(),
        cfg.steer_file.as_ref(),
    )?;

    let prefill_tile = cfg.prefill_tile.clamp(1, G4_MAX_PREFILL_TILE);
    let pass_rows = prefill_tile.max(spec_cfg.as_ref().map_or(1, |s| s.max_rows()));
    let mut dims = G4Dims::from_spec(&spec, pass_rows, norm)?;
    if n_lanes > 1 {
        dims.tap_keep = tap_want.as_ref().map_or_else(Vec::new, |w| w.tensors.clone());
    }
    dims.steer = steer_rt::at_load(tap_want.as_ref(), &dims, &kenv, cfg.fp8_calibrate)?;
    if let Some(sc) = spec_cfg.as_mut() {
        sc.tile = prefill_tile;
        sc.check_target(&dims)?;
    }
    let vis_load = match &vis_geo {
        Some(g) => Some(units::VisLoad::new(g.clone(), &spec, &dims, prefill_tile)?),
        None => None,
    };
    let mut plan = G4Plan::build(
        &dims,
        max_ctx,
        max_chunks,
        prefill_tile,
        spec_cfg.as_ref(),
        vis_load.as_ref(),
        aud_geo.as_ref(),
    );
    if let Some(w) = &tap_want {
        let _ = crate::engine::insight::plan(w, &tap_model, &mut plan.step_acts, true)?;
    }
    let lane_specs = if n_lanes > 1 {
        let mut ls = lanes_rt::G4LaneSpecs::build(
            n_lanes,
            &dims,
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
    let mut vision = vis_load
        .as_ref()
        .map(|vl| -> Result<vision::run::G4Vision, String> {
            let elf = kenv.fingerprint_hashes(vision::graphs::G4V_ELFS)?;
            Ok(vision::run::G4Vision::new(vl.geo.clone(), elf))
        })
        .transpose()?;
    if let (Some(v), Some(vl)) = (vision.as_mut(), vis_load.as_ref()) {
        max_ws = max_ws.max(v.compile_planned(&api, &cache, &driver_version)?);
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
        }
    }
    let mut audio = aud_geo
        .as_ref()
        .map(|g| -> Result<audio::run::G4Audio, String> {
            let elf = kenv.fingerprint_hashes(audio::graphs::G4A_ELFS)?;
            Ok(audio::run::G4Audio::new(g.clone(), elf))
        })
        .transpose()?;
    if let Some(a) = audio.as_mut() {
        max_ws = max_ws.max(a.compile_planned(&api, &cache, &driver_version)?);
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
        )?;
        max_ws = max_ws.max(lp.max_ws);
        Some(lp)
    } else {
        None
    };

    let ws_bytes = align_up(max_ws.max(MIN_SHARED_WORKSPACE_BYTES), 256);
    let weights_bytes = plan.weights_bytes();
    let (kv_bytes, ring_bytes, act_bytes, planned_total) = if n_lanes > 1 {
        let lp = lane_plan.as_ref().expect("lane_plan");
        let single_act_base = plan.act_bytes_without_sp(&lp.specs.sp_lane_specs);
        let ml = lanes_rt::plan_multilane_bytes(
            &dims,
            n_lanes,
            &plan.kv,
            &plan.rings,
            Some(&lp.specs),
            weights_bytes,
            single_act_base,
            ws_bytes,
        )?;
        (ml.kv_bytes, ml.ring_bytes, ml.act_bytes, ml.total)
    } else {
        (
            plan.kv_bytes(),
            plan.ring_bytes(),
            plan.act_bytes(),
            plan.total(ws_bytes),
        )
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
        requests,
    )?;
    eprintln!(
        "[gaudium] build-cache: done in {:.1}s",
        t_start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Every single-lane graph that writes a K/V cache or ring keeps it from the compiler's
    /// persistent-output reuse, in BF16 as in FP8 (#198).
    #[test]
    fn single_lane_graphs_keep_the_caches_they_write() {
        let d = G4Dims::from_spec(&e2b(), 256, G4NormMode::Row).unwrap();
        let step = build_step_graph(&d, 8192, 2, &[]);
        assert!(crate::engine::shared::drafts::dspine::tests::assert_partial_caches_kept(&step) > 0);
        assert!(step.persistent_reuse_off());
        let samp = build_step_samp_graph(&d, 8192, 2, &[]);
        assert!(crate::engine::shared::drafts::dspine::tests::assert_partial_caches_kept(&samp) > 0);
        for kind in d.kinds() {
            let gb = build_layer_graph(&d, kind, 256, 8192, 2, &[]);
            crate::engine::shared::drafts::dspine::tests::assert_partial_caches_kept(&gb);
        }
    }

    pub(crate) fn spec_json(extra_tc: &str, layers: usize, global_every: usize) -> String {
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
        // image rows attend both ways only where the checkpoint says so, and stand for its pad token
        assert!(!d.image_blocks);
        let mut b = b;
        let g4 = b.gemma4.as_mut().unwrap();
        (g4.bidirectional_vision, g4.pad_id) = (true, 3);
        let d = G4Dims::from_spec(&b, 256, G4NormMode::Vendor).unwrap();
        assert_eq!((d.image_blocks, d.pad), (true, 3));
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
