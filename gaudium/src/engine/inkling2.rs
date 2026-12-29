//! Intel Gaudi 2 execution engine for the Inkling 2 decoders (`inkling2`, `inkling2_loop`): BF16
//! weights with the checkpoint's 4-bit / 8-bit expert matrices reproduced exactly, non-speculative
//! decode, tiled prefill.
//!
//! What the family needs from the chip, and how this engine lays it out:
//!
//! - **Layer applications, not layers.** A middle span of the layers runs several times per
//!   token with shared weights. A layer's weights are bound once (`L<l>_*`); everything a pass
//!   over it keeps (K / V state, convolution history, activations) belongs to the *application*
//!   (`A<a>_*`), so the three passes of a looped layer have three caches.
//! - **Two attention kinds, two kinds of K / V state.** A *sliding* layer keeps the last
//!   positions in a ring of a power-of-two number of slots; a *global* layer keeps every
//!   position in chunk-major caches read one bucket of 4096-row chunks at a time. Neither
//!   has a rotary position code: position enters through a relative-position bias the layer
//!   projects from each row (a tiny block-diagonal GEMM gives every head its bias against the
//!   backward distance, stored reversed so a softmax block loads 64 of them in key order),
//!   through a per-position scale of the global layers' queries, and through short causal
//!   convolutions over the projected keys, values, the attention output and the expert output.
//! - **Short convolutions read rings of rows by position.** A pass first saves its projected
//!   rows into a ring (`gaudium_ik_save`), then convolves out of the ring: the rows before the
//!   pass and the rows of the pass come from one place, and a rejected draft row is simply
//!   written again.
//! - **Block attention residuals.** A layer's input is a softmax mix, by learned queries, of the
//!   block states (the inputs of every sixth layer) and its own partial state; from the second
//!   pass on, messages mixed from the previous pass's block states go through low-rank gates.
//! - **Dense-masked experts.** A layer's experts are one wide MLP on the matrix engine; the
//!   router's dense weight table zeroes the blocks a row did not select and the down GEMM
//!   accumulates the weighted sum. The matrix engine reads each weight once whatever the row
//!   count, so a pass of several rows costs little more than one row.
//!
//! Execution follows the engine pattern of this crate: every graph goes through `GraphBuilder`
//! (full fingerprint coverage, recipe cache), device memory is summed up front, allocated exactly
//! and sealed, prefill runs generic single-application recipes bound per application at launch,
//! and decode is one monolithic `synLaunch` per token with a pre-validated binding list.
//!
//! Speculative decoding verifies the last token and its drafts in one pass of several rows (a row
//! of a wider pass has the logits of a one-row step, so the stream is the `K = 0` stream). The
//! drafts come from the checkpoint's block drafter (`mtp.safetensors`, or a GGUF model's drafter
//! file beside it; child module `mtp`: its
//! context is computed from taps of the prefill tiles and of every verify pass, a block costs one
//! more launch) or from a known stream on the host (tests).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::core::budget::SequenceBudget;
use crate::core::hbm::HbmLedgerGuard;
use crate::core::inkling2::{
    final_states, hist_rows, msg_states, ring_slots, schedule, source_buffers_keep, wiring, IkApp,
    IkWire, IK_MAX_STATES,
};
use crate::engine::direct_pages::joint::{Attend, Heads, Numbers, PAGE};
use crate::engine::shared::spec::{chain_accept, SpecConfig, SpecMethod};
use crate::engine::{EngineConfig, GenParams, GenReport};
use crate::json::{parse_json, JsonValue};
use crate::kernels::{KernelEnv, INKLING2_GLUE};
use crate::live_report::LiveReporter;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::sampler::{sample_row, SampleParams};
use crate::synapse::device::{HbmArena, HpuDevice, PinnedBuf};
use crate::graph::GraphBuilder as NeutralGraph;
use crate::synapse::ffi::{SynDataType, SynapseApi};
use crate::synapse::graph::{CompiledRecipe, GraphBuilder, PreparedLaunch, TensorId};
use crate::synapse::ops::u32_params;
use crate::synapse::recipe_cache::RecipeCache;

use crate::engine::graph_shared::{self, mib, select_exact_bindings};
pub use crate::engine::graph_shared::{greedy_step_ahead_allowed, step_ahead_allowed_for, step_bucket};
use crate::verified::{
    align_up, ik_bias_off, ik_bias_width, ik_gate_off, ik_heads_width, ik_kx_width, ik_qx_width,
    ik_rel_off, ik_tile_last_row, HbmCat,
};

#[path = "inkling2_packer.rs"]
pub mod packer;

#[path = "inkling2_gguf.rs"]
pub mod gguf_source;

// Image input (vision tower, preprocessing, hand-over to the prefill).
#[path = "inkling2_vision.rs"]
pub mod vision;

// Prefix reuse: taking over the rows the card holds from the request before.
#[path = "inkling2_reuse.rs"]
mod reuse;
// The block drafter of the checkpoint's `mtp.safetensors` (speculative decoding).
#[path = "inkling2_mtp.rs"]
pub mod mtp;
// FP8 weight quantization & activation calibration helpers.
#[path = "inkling2_fp8.rs"]
pub mod fp8;
// readout: the drafter facts and the byte model of the launches for the live profile
#[path = "inkling2_readout.rs"]
mod readout;
// Parallel lanes (`--parallel N`) batched step / MTP runtime and per-lane arenas.
#[path = "inkling2_lanes.rs"]
mod lanes;
// The step taps of the NIC-core features and the capture (`engine/insight/`).
#[path = "inkling2_insight.rs"]
mod insight_rt;
// The Direct-SCAL engine: the same model description lowered to SCAL programs (#425).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod direct;
#[cfg(feature = "rapid-family")]
pub(crate) use direct::runtime::rapid;

/// The description of an Inkling 2 model's step tensors for the shared step taps
/// (`engine/insight/`), with BF16 or FP8 K / V: a unit is an application of the looped trunk.
pub fn tap_model(spec: &ModelSpec, kv_fp8: bool) -> Result<crate::engine::insight::TapModel, String> {
    let mut d = IkDims::from_spec(spec, 1)?;
    d.kv_fp8 = kv_fp8;
    Ok(insight_rt::tap_model(&d))
}

/// Largest expert count and top-K supported by the Inkling 2 routed MoE kernels.
pub const IK_RO_MAX_NE: u64 = 512;
pub const IK_RO_MAX_K: u64 = 12;

/// Whether `GAUDIUM_IK_STEP_PREFILL=1` is enabled in the environment.
pub fn step_prefill_from_env() -> bool {
    std::env::var("GAUDIUM_IK_STEP_PREFILL").is_ok_and(|v| v == "1")
}

/// Parses `GAUDIUM_IK_VERIFY_CHECK` (`2..=64`), returning `0` when unset or out of range.
pub fn verify_check_from_env() -> u64 {
    std::env::var("GAUDIUM_IK_VERIFY_CHECK")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&t| t > 1 && t <= 64)
        .unwrap_or(0)
}

/// Returns `GAUDIUM_IK_DUMP` if set in the environment.
pub fn dump_dir_from_env() -> Option<std::path::PathBuf> {
    std::env::var_os("GAUDIUM_IK_DUMP").map(std::path::PathBuf::from)
}

/// Returns `GAUDIUM_IK_MTP_DUMP` if set in the environment.
pub fn mtp_dump_dir_from_env() -> Option<std::path::PathBuf> {
    std::env::var_os("GAUDIUM_IK_MTP_DUMP").map(std::path::PathBuf::from)
}

/// Whether `spec`'s MoE dimensions fit the Inkling 2 routed expert kernels and fit in u64 pools.
pub fn inkling2_routed_ok(spec: &ModelSpec) -> bool {
    if !crate::verified::ikr_dims_valid(
        spec.hidden,
        spec.moe_intermediate,
        spec.n_experts,
        spec.experts_per_tok,
        IK_RO_MAX_NE,
        IK_RO_MAX_K,
    ) {
        return false;
    }
    let gu_tiles = crate::verified::ikr_gu_tiles(spec.moe_intermediate);
    let dn_tiles = crate::verified::ikr_dn_tiles(spec.hidden);
    [packer::IkExpertFmt::W4, packer::IkExpertFmt::W8]
        .into_iter()
        .all(|fmt| {
            packer::routed_layer_extents(fmt, spec.hidden, gu_tiles, spec.n_experts).is_ok()
                && packer::routed_layer_extents(
                    fmt,
                    spec.moe_intermediate,
                    dn_tiles,
                    spec.n_experts,
                )
                .is_ok()
        })
}

/// Draft count for Inkling 2's speculative drafter: clamps explicit `--draft-k` with
/// `verified::mtp_draft_count` and delegates an omitted width to `verified::ikr_mtp_width`.
fn inkling2_spec_draft_k(routed: bool, block: u64, draft_k: &[u64]) -> u64 {
    match draft_k.iter().copied().max() {
        Some(k) => crate::verified::mtp_draft_count(block, k),
        None => crate::verified::ikr_mtp_width(routed, block),
    }
}

/// Rows of one chunk of a global layer's K / V cache (the softmax kernel stages one chunk).
pub const IK_CHUNK: u64 = 4096;
/// Largest prefill tile planned into the activation scratch.
pub const IK_MAX_PREFILL_TILE: u64 = 256;
/// Largest prefill tile planned for a model with routed experts: a tile of at least
/// `IK_DENSE_PREFILL_MIN_ROWS` rows runs its experts in the dense form, which costs the same per
/// tile at any width, so the cap is the general one.
const IK_ROUTED_MAX_PREFILL_TILE: u64 = IK_MAX_PREFILL_TILE;
/// Smallest prefill tile whose applications expand the layer's packed experts to BF16 and run every
/// expert for every row on the matrix engine (with the routing weights masking the unselected ones)
/// in place of the routed W4/W8 kernels. The expansion costs the same at any width; the routed
/// kernels cost per row-expert pair. Measured on Inkling 2 Mini (#514), whole prompts: a 32-row
/// tile takes 204 ms dense and 414 ms routed, a 16-row tile 273 ms dense and 242 ms routed. Decode
/// and verify steps stay routed.
const IK_DENSE_PREFILL_MIN_ROWS: u64 = 32;

/// The tile widths whose application graphs bound the prefill scratch of a plan with tiles of up
/// to `tile` rows: the widest tile, and with dense experts there also the widest tile that stays
/// routed (each form's buffers grow with the width).
// TODO(rusty-bends-overhaul): every width ik_tile_at can return (<= tile) is bounded by a planned width of the same expert form
fn ik_plan_app_widths(routed: bool, tile: u64) -> Vec<u64> {
    let mut w = vec![tile];
    if ik_dense_prefill(routed, tile) && IK_DENSE_PREFILL_MIN_ROWS > 1 {
        w.push(IK_DENSE_PREFILL_MIN_ROWS - 1);
    }
    w
}

/// A prefill tile of `t` rows runs its routed experts in the dense form.
// TODO(rusty-bends-overhaul): dense prefill iff routed && t >= IK_DENSE_PREFILL_MIN_ROWS; plans size both forms' scratch
fn ik_dense_prefill(routed: bool, t: u64) -> bool {
    routed && t >= IK_DENSE_PREFILL_MIN_ROWS
}
/// Smallest prefill tile the memory planner falls back to before refusing a configuration.
const IK_MIN_PREFILL_TILE: u64 = 8;
/// Shared recipe workspace floor, so lazily compiled recipes never need a device allocation.
const MIN_SHARED_WORKSPACE_BYTES: u64 = 256 * 1024 * 1024;
/// Reusable pinned host staging buffer for chunked weight uploads and state zeroing.
const STAGE_BUF_BYTES: usize = 64 * 1024 * 1024;
use crate::core::hbm::HBM_HEADROOM_BYTES;

/// Kernel ELFs every Inkling 2 graph may be handed by the graph-compiler glue.
const INKLING2_ELFS: &[&str] = &[
    "GAUDIUM_IKMIX_ELF",
    "GAUDIUM_IKMIXF_ELF",
    "GAUDIUM_IKGIN_ELF",
    "GAUDIUM_IKMGATE_ELF",
    "GAUDIUM_IKMGATEF_ELF",
    "GAUDIUM_IKNORM_ELF",
    "GAUDIUM_IKSAVE_ELF",
    "GAUDIUM_IKCONVA_ELF",
    "GAUDIUM_IKCONVM_ELF",
    "GAUDIUM_IKQPREP_ELF",
    "GAUDIUM_IKKVPREP_ELF",
    "GAUDIUM_IKSOFT_ELF",
    "GAUDIUM_IKCOMB_ELF",
    "GAUDIUM_IKROUTE_ELF",
    "GAUDIUM_IKACT_ELF",
    "GAUDIUM_IKARGMAX_ELF",
    "GAUDIUM_GARMSNORM_ELF",
];

/// Additional kernel ELFs used when Inkling 2 executes its routed expert path.
const INKLING2_ROUTED_ELFS: &[&str] = &[
    "GAUDIUM_IKROUTER_ELF",
    "GAUDIUM_IKPLAN_ELF",
    "GAUDIUM_IKW4Q8_ELF",
    "GAUDIUM_IKW8Q8_ELF",
    "GAUDIUM_IKW4GU_ELF",
    "GAUDIUM_IKW4DN_ELF",
    "GAUDIUM_IKW8GU_ELF",
    "GAUDIUM_IKW8DN_ELF",
    "GAUDIUM_IKW4COMB_ELF",
    "GAUDIUM_IKDQW4GU_ELF",
    "GAUDIUM_IKDQW4DN_ELF",
    "GAUDIUM_IKDQW8GU_ELF",
    "GAUDIUM_IKDQW8DN_ELF",
];

/// Additional kernel ELFs used when Inkling 2 executes FP8 attention & KV cache (`--kv-cache fp8`).
const INKLING2_KV8_ELFS: &[&str] = &[
    "GAUDIUM_IKQPREP8_ELF",
    "GAUDIUM_IKKVPREP8_ELF",
    "GAUDIUM_IKSOFT8_ELF",
    "GAUDIUM_IKCOMB8_ELF",
];

/// Geometry of one Inkling 2 configuration: the model's shapes and the sizes that depend on the
/// widest pass (`rows`).
#[derive(Debug, Clone)]
pub struct IkDims {
    pub hid: u64,
    pub head_dim: u64,
    pub nh: u64,
    pub nkv: u64,
    pub gq: u64,
    pub ne: u64,
    pub ek: u64,
    pub ef: u64,
    pub taps: u64,
    pub d_rel: u64,
    pub extent: u64,
    pub window: u64,
    pub rank: u64,
    /// Channels the gates' bottleneck rows are stored at (`rank`, or more with the rest zero).
    pub rank_w: u64,
    /// Where the heads' sinks sit in the query projection's rows; `None`: a product of their own.
    pub sink_off: Option<u64>,
    /// Embedding rows, rows the model can emit, rows of the device unembedding (whole blocks).
    pub vocab_in: u64,
    pub vocab_out: u64,
    pub vocab_pad: u64,
    pub n_layers: usize,
    pub apps: Vec<IkApp>,
    pub wires: Vec<IkWire>,
    pub final_states: Vec<usize>,
    pub n_msg_states: u64,
    /// Slots of a sliding layer's K / V ring; rows of a convolution's history ring.
    pub ring: u64,
    pub hist: u64,
    /// Rows of one chunk of a global layer's K / V cache ([`IK_CHUNK`] unless the backend sets it).
    pub chunk: u64,
    /// Channels of the query-side projection, of one head's bias table, and the table's offset.
    pub qw: u64,
    pub bw: u64,
    pub boff: u64,
    pub eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub gate_cap: f32,
    pub up_cap: f32,
    pub route_scale: f32,
    pub log_floor: u64,
    pub log_alpha: f32,
    pub logit_softcap: f32,
    /// The message gates' second projection accumulates in f32 (as the reference does).
    pub fg_f32: bool,
    /// Routed expert execution (`verified::ikr_use_routed`) and per-layer weight format.
    pub routed: bool,
    pub layer_fmt: Vec<packer::IkExpertFmt>,
    /// Every graph runs the experts as one routed pass over expanded banks (the Direct backend),
    /// whatever its rows.
    pub pieced: bool,
    /// The most rows times K/V chunks the global attention of a prompt tile computes at once; a tile with
    /// more does it in two halves ([`IkDims::halved`]).
    pub attend: u64,
    /// The expanded banks hold FP8 codes with a scale a column (`--precision hybrid-moe-fp8` of the
    /// Direct backend).
    pub fp8_banks: bool,
    /// FP8 non-expert attention projections (`fp8_143`, `--precision fp8`).
    pub fp8: bool,
    /// FP8 K / V caches, Q blocks, and attention weights `P` (`fp8_143`, `--kv-cache fp8`).
    pub kv_fp8: bool,
    pub kv_q_mul_s: f32,
    pub kv_q_mul_g: f32,
    pub kv_k_mul: f32,
    pub kv_v_mul: f32,
    pub kv_p_mul: f32,
    /// Applications a debug run builds (all of them unless cut short).
    pub n_apps: usize,
    /// Sources a prefill tile keeps in their buffers until it ends (the drafter's taps).
    pub keep_srcs: Vec<usize>,
    /// The block drafter a Direct load runs beside the model.
    pub drafter: Option<mtp::MtpConfig>,
    /// The step taps this load asks for (`engine/insight/`): their tensors are given slot
    /// buffers, and the batched step keeps them persistent. `None`: every feature is off.
    pub insight: Option<crate::engine::insight::Want>,
}

impl IkDims {
    /// Builds the geometry for passes of at most `rows` rows.
    pub fn from_spec(spec: &ModelSpec, rows: u64) -> Result<Self, String> {
        let ik = spec
            .inkling2
            .as_ref()
            .ok_or("Inkling 2 engine: config.json is not an Inkling 2 model")?;
        spec.validate().map_err(|e| e.to_string())?;
        ik_vocab_ok(spec.vocab, ik.unpadded_vocab)?;
        let apps = schedule(spec, ik);
        let (wires, fin) = wiring(&apps);
        debug_assert_eq!(fin.len() as u64, final_states(spec, ik));
        let n_apps = apps.len();
        Ok(Self {
            hid: spec.hidden,
            head_dim: spec.head_dim,
            nh: spec.n_heads,
            nkv: spec.n_kv_heads,
            gq: spec.n_heads / spec.n_kv_heads,
            ne: spec.n_experts,
            ek: spec.experts_per_tok,
            ef: spec.moe_intermediate,
            taps: ik.conv_taps,
            d_rel: ik.d_rel,
            extent: ik.rel_extent,
            window: ik.window,
            rank: ik.gate_rank,
            rank_w: ik.gate_rank,
            sink_off: None,
            vocab_in: spec.vocab,
            vocab_out: ik.unpadded_vocab,
            vocab_pad: align_up(ik.unpadded_vocab, 128),
            n_layers: spec.n_layers as usize,
            apps,
            wires,
            final_states: fin,
            n_msg_states: msg_states(ik),
            ring: ring_slots(ik, rows)?,
            hist: hist_rows(ik, rows)?,
            chunk: IK_CHUNK,
            qw: ik_qx_width(spec.n_heads, ik.d_rel),
            bw: ik_bias_width(ik.rel_extent),
            boff: ik_bias_off(ik.rel_extent),
            eps: spec.rms_eps as f32,
            qk_clip: ik.qk_clip as f32,
            rel_clip: ik.rel_clip as f32,
            gate_cap: ik.gate_softcap as f32,
            up_cap: ik.up_softcap as f32,
            route_scale: ik.route_scale as f32,
            log_floor: ik.log_floor,
            log_alpha: ik.log_alpha as f32,
            logit_softcap: ik.logit_softcap as f32,
            fg_f32: true,
            routed: spec.moe_routed,
            layer_fmt: vec![packer::IkExpertFmt::W8; spec.n_layers as usize],
            pieced: false,
            attend: u64::MAX,
            fp8_banks: false,
            fp8: false,
            kv_fp8: false,
            kv_q_mul_s: 1.0,
            kv_q_mul_g: 1.0,
            kv_k_mul: 1.0,
            kv_v_mul: 1.0,
            kv_p_mul: 1.0,
            n_apps,
            keep_srcs: Vec::new(),
            drafter: None,
            insight: None,
        })
    }

    /// Whether the step taps read the step tensor `name` (`A<a>_out`, `A<a>_qb`).
    pub fn tapped(&self, name: &str) -> bool {
        self.insight.as_ref().is_some_and(|w| w.tensors.iter().any(|t| t == name))
    }

    /// The part of a batched step's recipe name that says which of its tensors the taps keep
    /// (empty without taps: the recipes of a load without them are unchanged).
    pub fn tap_tag(&self) -> String {
        let Some(w) = &self.insight else { return String::new() };
        let mut tag = String::from("_NC");
        for t in &w.tensors {
            match crate::nic::options::parse_tensor(t) {
                Some((a, crate::nic::options::TapKind::Hidden)) => tag.push_str(&format!("o{a}")),
                Some((a, crate::nic::options::TapKind::Query)) => tag.push_str(&format!("q{a}")),
                None => {}
            }
        }
        tag
    }

    /// The expert pass of the Direct backend at these dimensions, if it has one.
    pub(crate) fn pieces(&self) -> Result<super::direct_experts::pieces::Experts, String> {
        use super::direct_experts::pieces::{Experts, ROUTES};
        let of = |v: u64| u32::try_from(v).map_err(|e| e.to_string());
        let experts = Experts::new(of(self.hid)?, of(self.ef)?, of(self.ne)?).filter(|_| self.ek == u64::from(ROUTES));
        experts.map(|e| e.coded(self.fp8_banks)).ok_or_else(|| {
            format!("{} experts of {} x {} with {} routes a row have no Direct pass", self.ne, self.hid, self.ef, self.ek)
        })
    }

    /// Whether a prompt tile of `t` rows that reads `nch` chunks computes its global attention in halves.
    // TODO(rusty-bends-overhaul): a tile in halves has an even number of rows.
    pub(crate) fn halved(&self, t: u64, nch: u64) -> bool {
        t > 1 && t % 2 == 0 && t.saturating_mul(nch) > self.attend
    }

    /// As the Direct backend runs the model: [`IkDims::pieced`].
    pub(crate) fn with_pieces(mut self) -> Self {
        self.pieced = true;
        // Its softmax masks the ends of a head's bias window by distance, so a window is its
        // extent alone and four heads' windows are one product of the matrix engine's fast walk.
        (self.bw, self.boff) = (self.extent, self.extent - 1);
        // The gates' bottleneck takes whole blocks of 128 channels (the rest stay zero), and the
        // sinks go behind the projections of the queries: neither is a product of its own shape.
        self.rank_w = self.rank.next_multiple_of(128);
        self.sink_off = Some(self.qw);
        self.qw += self.nh.next_multiple_of(128);
        self
    }

    pub(crate) fn with_fp8_banks(mut self, fp8: bool) -> Self {
        self.fp8_banks = fp8;
        self
    }

    /// Channels of one block of a gate's f32 rows `[f | g]`, and the blocks: the widest the matrix
    /// engine's fast walk takes on the Direct backend, all in one elsewhere.
    // TODO(rusty-bends-overhaul): cols * blocks == 2 * hid and cols is a multiple of 128.
    pub(crate) fn gate_blocks(&self) -> (u64, u64) {
        let n = 2 * self.hid;
        let cols = (1..=8).rev().map(|c| 512 * c).find(|&c| self.pieced && n % c == 0).unwrap_or(n);
        (cols, n / cols)
    }

    pub fn with_routed(mut self, routed: bool, layer_fmt: Vec<packer::IkExpertFmt>) -> Self {
        self.routed = routed;
        if !layer_fmt.is_empty() {
            self.layer_fmt = layer_fmt;
        }
        self
    }

    pub fn with_fp8(mut self, fp8: bool) -> Self {
        self.fp8 = fp8;
        self
    }

    pub fn with_kv_fp8(mut self, kv_fp8: bool, max_ctx: u64) -> Result<Self, String> {
        self.kv_fp8 = kv_fp8;
        self.ring = crate::verified::ikf_kv_ring_min(self.ring, kv_fp8);
        if !crate::verified::ikf_kv_shape_ok(
            self.head_dim,
            self.ring,
            self.chunk,
            crate::core::inkling2::IK_MAX_RING_SLOTS,
            kv_fp8,
        ) {
            return Err(format!(
                "Inkling 2 KV geometry (head_dim={}, ring={}, chunk={}, max_slots={}, kv_fp8={kv_fp8}) fails ikf_kv_shape_ok",
                self.head_dim,
                self.ring,
                self.chunk,
                crate::core::inkling2::IK_MAX_RING_SLOTS,
            ));
        }
        if kv_fp8 {
            let (qs, qg, k, v, p) = fp8::kv8_multipliers(&self, max_ctx)?;
            self.kv_q_mul_s = qs;
            self.kv_q_mul_g = qg;
            self.kv_k_mul = k;
            self.kv_v_mul = v;
            self.kv_p_mul = p;
        }
        Ok(self)
    }

    /// Suffix in decode-step recipe names distinguishing routed, FP8-weight, and KV8 variants.
    pub fn step_tag(&self) -> String {
        let mut tag = String::new();
        if self.routed {
            let mut mask = 0u64;
            for (l, fmt) in self.layer_fmt.iter().enumerate() {
                if l < 64 && matches!(fmt, packer::IkExpertFmt::W4) {
                    mask |= 1u64 << l;
                }
            }
            tag.push_str(&format!("_R{mask:x}"));
        }
        if self.fp8 {
            tag.push_str("_F8");
        }
        if self.kv_fp8 {
            tag.push_str("_KV8");
        }
        tag
    }

    /// Channels of a layer's key / value projection (the global layers add the convolution taps).
    pub fn kxw(&self, sliding: bool) -> u64 {
        ik_kx_width(self.nkv, if sliding { 0 } else { self.taps })
    }

    /// Whether layer `l` attends a sliding window.
    pub fn layer_sliding(&self, l: usize) -> bool {
        self.apps
            .iter()
            .find(|a| a.layer == l)
            .is_some_and(|a| a.sliding)
    }

    /// Whether layer `l` is part of the looped span (it has message gates).
    pub fn layer_looped(&self, l: usize) -> bool {
        self.apps.iter().any(|a| a.layer == l && a.looped) && self.apps.iter().any(|a| a.msgs)
    }

    /// The block states the final mix reads: those behind the last layer, or, for a debug run cut
    /// short, the ones its last application's MLP mix saw.
    pub fn fin_states(&self) -> &[usize] {
        if self.n_apps == self.apps.len() {
            &self.final_states
        } else {
            &self.wires[self.n_apps - 1].mlp_states
        }
    }

    /// The applications this configuration runs.
    pub fn run_apps(&self) -> &[IkApp] {
        &self.apps[..self.n_apps]
    }

    /// The distinct application kinds of the prefill recipes.
    pub fn kinds(&self) -> Vec<IkKind> {
        let mut v = Vec::new();
        for a in self.run_apps() {
            let k = IkKind {
                sliding: a.sliding,
                msgs: a.msgs,
                expert_fmt: self.routed.then(|| self.layer_fmt[a.layer]),
            };
            if !v.contains(&k) {
                v.push(k);
            }
        }
        v
    }
}

/// The shape of an application's recipe: its attention kind, whether it receives messages, and
/// optional routed expert weight precision (`None` = dense-masked BF16).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct IkKind {
    pub sliding: bool,
    pub msgs: bool,
    pub expert_fmt: Option<packer::IkExpertFmt>,
}

impl IkKind {
    fn tag(self) -> &'static str {
        match (self.sliding, self.msgs, self.expert_fmt) {
            (true, false, None) => "s",
            (true, true, None) => "sm",
            (false, false, None) => "g",
            (false, true, None) => "gm",
            (true, false, Some(packer::IkExpertFmt::W4)) => "w4s",
            (true, true, Some(packer::IkExpertFmt::W4)) => "w4sm",
            (false, false, Some(packer::IkExpertFmt::W4)) => "w4g",
            (false, true, Some(packer::IkExpertFmt::W4)) => "w4gm",
            (true, false, Some(packer::IkExpertFmt::W8)) => "w8s",
            (true, true, Some(packer::IkExpertFmt::W8)) => "w8sm",
            (false, false, Some(packer::IkExpertFmt::W8)) => "w8g",
            (false, true, Some(packer::IkExpertFmt::W8)) => "w8gm",
        }
    }
}

/// The prefill tile at row `pos` with `left` prompt rows to go, as the prefill runs it: the
/// prompt rows it takes, its width (the shared ladder rule, `prefill_shapes::ladder_tile`: padded
/// up the ladder when the padding fits in the context, split into smaller ladder tiles near its
/// end) and the KV-chunk bucket its global layers read. It sees `left` only through
/// `left.min(tile)`.
fn ik_tile_at(pos: u64, left: u64, tile: u64, max_ctx: u64, max_chunks: u64) -> (u64, u64, u64) {
    let (tv, t) =
        crate::engine::prefill_shapes::ladder_tile(left, tile, max_ctx.saturating_sub(pos), true);
    (tv, t, step_bucket((pos + t).div_ceil(IK_CHUNK), max_chunks))
}

/// Every `(tile width, KV-chunk bucket)` a prefill of a prompt of up to `max_ctx` rows asks for,
/// from any row prefix reuse leaves it at.
fn ik_prefill_keys(max_ctx: u64, tile: u64, max_chunks: u64) -> std::collections::BTreeSet<(u64, u64)> {
    crate::engine::prefill_shapes::every_prompt(
        max_ctx,
        crate::engine::prefill_shapes::Starts::Any { cap: tile },
        |pos, left| {
            let (tv, t, nch) = ik_tile_at(pos, left, tile, max_ctx, max_chunks);
            (tv, (t, nch))
        },
    )
}

// ============================================================================
// Pure graph builders (host-testable without the card)
// ============================================================================

fn f32_bits(v: f32) -> u32 {
    v.to_bits()
}

/// Attention projection `y {n, t} = W {k, n}^T . x {k, t}`: uses FP8 when enabled on the graph.
fn ik_attn_linear_as(
    gb: &mut NeutralGraph,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
    persistent: bool,
) -> TensorId {
    if gb.fp8_weights() {
        if persistent {
            crate::engine::fp8_graph::add_linear_fp8(gb, x, w_name, k, n, t, y_name)
        } else {
            crate::engine::fp8_graph::add_linear_fp8_interm(gb, x, w_name, k, n, t, y_name)
        }
    } else {
        ik_linear_as(gb, x, w_name, k, n, t, y_name, persistent)
    }
}

/// Attention projection `y {n, t} = W {k, n}^T . x {k, t}`: uses FP8 when enabled on the graph.
fn ik_attn_linear(
    gb: &mut NeutralGraph,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
) -> TensorId {
    ik_attn_linear_as(gb, x, w_name, k, n, t, y_name, true)
}

/// BF16 linear projection `y {n, t} = W {k, n}^T . x {k, t}`.
fn ik_linear_as(
    gb: &mut NeutralGraph,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
    persistent: bool,
) -> TensorId {
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[k, n]);
    let y = if persistent {
        gb.add_persistent_tensor(y_name, SynDataType::Bf16, &[n, t])
    } else {
        gb.add_intermediate(y_name, SynDataType::Bf16, &[n, t])
    };
    gb.op_gemm(format!("{y_name}_gemm"), x, w, y, false, true);
    y
}

/// BF16 linear projection `y {n, t} = W {k, n}^T . x {k, t}`.
fn ik_linear(
    gb: &mut NeutralGraph,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
) -> TensorId {
    ik_linear_as(gb, x, w_name, k, n, t, y_name, true)
}

/// A second view of `x` with other dims (no data moves: a workspace tensor behind a reshape).
fn ik_view(
    gb: &mut NeutralGraph,
    x: TensorId,
    name: &str,
    dtype: SynDataType,
    dims: &[u64],
) -> TensorId {
    let v = gb.add_intermediate(name, dtype, dims);
    gb.op_reshape(format!("{name}_rs"), x, v);
    v
}

/// Linear projection of BF16 rows with an f32 result `y {n, t}` (a batch of one on the matrix
/// engine, whose batched product accumulates into f32). The weight tensor is `{k, n, 1}`.
fn ik_linear_f32_as(
    gb: &mut NeutralGraph,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
    persistent: bool,
) -> TensorId {
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[k, n, 1]);
    let x3 = ik_view(gb, x, &format!("{y_name}_x3"), SynDataType::Bf16, &[k, t, 1]);
    let y3 = if persistent {
        gb.add_persistent_tensor(format!("{y_name}3"), SynDataType::Float, &[n, t, 1])
    } else {
        gb.add_intermediate(format!("{y_name}3"), SynDataType::Float, &[n, t, 1])
    };
    gb.op_batch_gemm(format!("{y_name}_gemm"), x3, w, y3, false, true);
    ik_view(gb, y3, y_name, SynDataType::Float, &[n, t])
}

/// Linear projection of BF16 rows with an f32 result `y {n, t}` (a batch of one on the matrix
/// engine, whose batched product accumulates into f32). The weight tensor is `{k, n, 1}`.
fn ik_linear_f32(
    gb: &mut NeutralGraph,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
) -> TensorId {
    ik_linear_f32_as(gb, x, w_name, k, n, t, y_name, true)
}

fn record_elfs(gb: &mut NeutralGraph, elf_hashes: &[(String, String)]) {
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
}

fn ik_graph_ir(name: String, elf_hashes: &[(String, String)]) -> NeutralGraph {
    let mut gb = NeutralGraph::new(name);
    record_elfs(&mut gb, elf_hashes);
    gb
}

fn ik_graph_for_ir(d: &IkDims, name: String, elf_hashes: &[(String, String)]) -> NeutralGraph {
    let mut gb = ik_graph_ir(name, elf_hashes);
    gb.set_fp8_weights(d.fp8);
    gb.set_noreuse(d.fp8);
    gb
}

fn ik_graph(name: String, elf_hashes: &[(String, String)]) -> GraphBuilder {
    ik_graph_ir(name, elf_hashes).into()
}

fn ik_graph_for(d: &IkDims, name: String, elf_hashes: &[(String, String)]) -> GraphBuilder {
    ik_graph_for_ir(d, name, elf_hashes).into()
}

/// Where one application's inputs and state come from.
struct IkIo<'a> {
    /// Tensor-name prefix of the layer's weights (`"L7_"`, or `"L_"` generic).
    lpfx: &'a str,
    /// Prefix of the application's state, control words and activations (`"A19_"`, or `"A_"`).
    apfx: &'a str,
    x_in: TensorId,
    /// The four state inputs of the mixes (slots beyond the application's count hold any tensor).
    states: [TensorId; 4],
    /// Message sources (the previous pass's block states, then its last output) and their
    /// control words; `None` for an application without messages.
    msg: Option<([TensorId; 4], TensorId, TensorId)>,
    /// The position of the first row of every lane; the rows are the lanes' in equal parts.
    cursors: &'a [TensorId],
    /// The position of the first row of the second half, for the attention of one stream in halves.
    second_half: Option<TensorId>,
    tau: TensorId,
    /// A routed application runs its experts in the dense form (`ik_dense_prefill`).
    dense_experts: bool,
}

/// Appends one message gate: `out {hid, t, 1} = (1 - tanh(f)) h + tanh(g) m` with the gate rows
/// projected from the normalised pair `[h | m]` through the rank-`rank` bottleneck.
#[allow(clippy::too_many_arguments)]
fn append_ik_gate(
    gb: &mut NeutralGraph,
    d: &IkDims,
    io: &IkIo<'_>,
    which: &str,
    h: TensorId,
    jh: u32,
    m: TensorId,
    jm: u32,
    t: u64,
) -> TensorId {
    let (l, a, hid) = (io.lpfx, io.apfx, d.hid);
    let gin = gb.add_persistent_tensor(format!("{a}gi_{which}"), SynDataType::Bf16, &[2 * hid, t]);
    gb.add_node(
        "gaudium_ik_gin",
        format!("{a}gin_{which}"),
        &[h, m],
        &[gin],
        &u32_params(&[jh, jm, f32_bits(d.eps)]),
    );
    let gd = ik_linear(gb, gin, &format!("{l}W_gd_{which}"), 2 * hid, d.rank_w, t, &format!("{a}gd_{which}"));
    let (w_gf, fg) = (format!("{l}W_gf_{which}"), format!("{a}fg_{which}"));
    let fg = if d.pieced {
        // one product per block of channels
        let (cols, blocks) = d.gate_blocks();
        let x3 = ik_view(gb, gd, &format!("{fg}_x3"), SynDataType::Bf16, &[d.rank_w, t, 1]);
        let w = gb.get_or_add_persistent_tensor(w_gf, SynDataType::Bf16, &[d.rank_w, cols, blocks]);
        let y = gb.add_persistent_tensor(fg.clone(), SynDataType::Float, &[cols, t, blocks]);
        gb.op_batch_gemm(format!("{fg}_gemm"), x3, w, y, false, true);
        y
    } else if d.fg_f32 {
        ik_linear_f32(gb, gd, &w_gf, d.rank_w, 2 * hid, t, &fg)
    } else {
        ik_linear(gb, gd, &w_gf, d.rank_w, 2 * hid, t, &fg)
    };
    let out = gb.add_persistent_tensor(format!("{a}go_{which}"), SynDataType::Float, &[hid, t, 1]);
    gb.add_node(
        "gaudium_ik_mgate",
        format!("{a}mgate_{which}"),
        &[h, m, fg],
        &[out],
        &u32_params(&[jh, jm]),
    );
    out
}

/// The prefix of what lane `j` of `lanes` alone has: its caches, rings and histories, and its attention.
fn ik_lane_pfx(lanes: usize, j: usize, apfx: &str) -> String {
    if lanes == 1 { apfx.into() } else { format!("s{j}_{apfx}") }
}

/// The `own` rows of every lane of `x`, `width` values each.
fn ik_lane_rows(gb: &mut NeutralGraph, x: TensorId, dt: SynDataType, width: u64, own: u64, lanes: usize, name: &str) -> Vec<TensorId> {
    if lanes == 1 {
        return vec![x];
    }
    let parts: Vec<TensorId> = (0..lanes).map(|j| gb.add_intermediate(format!("{name}_s{j}"), dt, &[width, own])).collect();
    gb.op_split(format!("{name}_split"), x, &parts, 1);
    parts
}

/// What a lane makes of rows that [`ik_lanes_joined`] puts together.
fn ik_lane_part(gb: &mut NeutralGraph, lanes: usize, name: &str, dt: SynDataType, dims: &[u64]) -> TensorId {
    if lanes == 1 { gb.add_persistent_tensor(name, dt, dims) } else { gb.add_intermediate(name, dt, dims) }
}

/// The lanes' rows behind one another as `name`, `rows` in all.
fn ik_lanes_joined(gb: &mut NeutralGraph, parts: &[TensorId], dt: SynDataType, width: u64, rows: u64, name: &str) -> TensorId {
    if let [one] = parts {
        return *one;
    }
    let out = gb.add_persistent_tensor(name, dt, &[width, rows]);
    gb.op_concat(format!("{name}_join"), parts, out, 1);
    out
}

/// The attention of `t` rows of one stream behind its projected queries, output gates, keys and
/// values: `core {heads, t}`. `a` is the prefix of its caches and of what it computes, `l` that of the
/// layer's weights.
#[allow(clippy::too_many_arguments)]
fn append_ik_attention(
    gb: &mut NeutralGraph,
    d: &IkDims,
    l: &str,
    a: &str,
    [qx, sink, kx, vx]: [TensorId; 4],
    cursor: TensorId,
    tau: TensorId,
    sliding: bool,
    t: u64,
    nch: u64,
    lanes: usize,
) -> Result<TensorId, String> {
    let seen = append_ik_scores(gb, d, l, [a, a], qx, Some([kx, vx]), cursor, tau, sliding, t, nch)?;
    let core = ik_lane_part(gb, lanes, &format!("{a}core"), SynDataType::Bf16, &[ik_heads_width(d.nh), t]);
    append_ik_combine(gb, d, a, seen, [qx, sink], core, if sliding { 1 } else { nch });
    Ok(core)
}

/// [`append_ik_attention`] in two halves of the rows, the second of which starts at `cursors[1]`: the keys and
/// values of all rows are stored before the first, and both use the same bytes for their scores and
/// probabilities, which are then half as large. A row sees the keys up to its own position alone, so the
/// halves have the values of the whole.
// TODO(rusty-bends-overhaul): every row is in one half, at the position cursors[0] + its row, and no half
// reads a score or probability of the other.
#[allow(clippy::too_many_arguments)]
fn append_ik_attention_halved(
    gb: &mut NeutralGraph,
    d: &IkDims,
    l: &str,
    a: &str,
    [qx, sink, kx, vx]: [TensorId; 4],
    cursors: [TensorId; 2],
    tau: TensorId,
    t: u64,
    nch: u64,
) -> Result<TensorId, String> {
    let (bf, own, width) = (SynDataType::Bf16, t / 2, ik_heads_width(d.nh));
    let qs = ik_lane_rows(gb, qx, bf, d.qw, own, 2, &format!("{a}qx"));
    let sinks = match d.sink_off {
        Some(_) => qs.clone(),
        None => ik_lane_rows(gb, sink, bf, d.nh, own, 2, &format!("{a}sink")),
    };
    let names = [0, 1].map(|j| format!("{a}half{j}_"));
    let mut seen = Vec::with_capacity(2);
    for j in 0..2 {
        let store = (j == 0).then_some([kx, vx]);
        seen.push(append_ik_scores(gb, d, l, [a, &names[j]], qs[j], store, cursors[j], tau, false, own, nch)?);
    }
    // (behind both, for the program that reads the rows together has to write all of them)
    let mut cores = Vec::with_capacity(2);
    for j in 0..2 {
        let core = gb.add_intermediate(format!("{}core", names[j]), bf, &[width, own]);
        append_ik_combine(gb, d, &names[j], seen[j], [qs[j], sinks[j]], core, nch);
        cores.push(core);
    }
    Ok(ik_lanes_joined(gb, &cores, bf, width, t, &format!("{a}core")))
}

/// The attention of `t` rows up to the sums over the values and the softmax's statistics. `store`: the
/// projected keys and values of the tile, if they still have to go into the caches. What only one part of a
/// tile needs is named by the second prefix, what the parts have in turn and the caches by the first.
#[allow(clippy::too_many_arguments)]
fn append_ik_scores(
    gb: &mut NeutralGraph,
    d: &IkDims,
    l: &str,
    [a, own]: [&str; 2],
    qx: TensorId,
    store: Option<[TensorId; 2]>,
    cursor: TensorId,
    tau: TensorId,
    sliding: bool,
    t: u64,
    nch: u64,
) -> Result<[TensorId; 2], String> {
    let (f32t, bf) = (SynDataType::Float, SynDataType::Bf16);
    // the projected rows by position, for the short convolutions
    let kvw = 128 * d.nkv;
    let raw = store.map(|[kx, vx]| {
        let kraw = gb.get_or_add_persistent_tensor(format!("{a}kraw"), bf, &[kvw, d.hist]);
        let vraw = gb.get_or_add_persistent_tensor(format!("{a}vraw"), bf, &[kvw, d.hist]);
        gb.add_node("gaudium_ik_save", format!("{a}save_k"), &[kx, cursor], &[kraw], &u32_params(&[0]));
        gb.add_node("gaudium_ik_save", format!("{a}save_v"), &[vx, cursor], &[vraw], &u32_params(&[0]));
        [kraw, vraw, kx, vx]
    });

    // queries and relative states
    let kv_dt = if d.kv_fp8 { SynDataType::Fp8_143 } else { bf };
    let (c, nchx) = if sliding { (d.ring, 1) } else { (d.chunk, nch) };
    let b = d.nkv * nchx;
    let r = d.gq * t;
    let ng = d.nh / 8;
    let qsc = gb.get_or_add_persistent_tensor(format!("{l}qsc"), f32t, &[128, d.nh]);
    let rsc = gb.get_or_add_persistent_tensor(format!("{l}rsc"), f32t, &[128, ng]);
    // (a Direct product takes the same queries for every chunk of keys)
    let qb = gb.get_or_add_persistent_tensor(format!("{a}qb"), kv_dt, &[128, r, if d.pieced { d.nkv } else { b }]);
    let rs = gb.get_or_add_persistent_tensor(format!("{a}rs"), bf, &[128, ng * t]);
    let mut qprep_params = vec![
        0,
        d.nkv as u32,
        ik_rel_off(d.nh) as u32,
        u32::from(!sliding),
        f32_bits(d.qk_clip),
        f32_bits(d.rel_clip),
    ];
    if d.kv_fp8 {
        qprep_params.push(f32_bits(if sliding { d.kv_q_mul_s } else { d.kv_q_mul_g }));
    }
    gb.add_node(
        "gaudium_ik_qprep",
        format!("{own}qprep"),
        &[qx, qsc, rsc, tau, cursor],
        &[qb, rs],
        &u32_params(&qprep_params),
    );

    // keys and values into the ring / cache
    let (kk, vk) = if sliding { ("kring", "vring") } else { ("kcache", "vcache") };
    let kc = gb.get_or_add_persistent_tensor(format!("{a}{kk}"), kv_dt, &[128, c, b]);
    let vc_dims = if d.pieced { [kvw, c, nchx] } else { [128, c, b] };
    let vc = gb.get_or_add_persistent_tensor(format!("{a}{vk}"), kv_dt, &vc_dims);
    if let Some([kraw, vraw, kx, vx]) = raw {
        let kcw = gb.get_or_add_persistent_tensor(format!("{l}kcw"), f32t, &[kvw, d.taps]);
        let vcw = gb.get_or_add_persistent_tensor(format!("{l}vcw"), f32t, &[kvw, d.taps]);
        let isd_kv = if sliding {
            ((d.taps + 1) as f32).powf(-0.5)
        } else {
            ((2 * d.taps + 1) as f32).powf(-0.5)
        };
        let mut kvprep_params = vec![
            0,
            u32::from(sliding),
            u32::from(!sliding),
            kvw as u32,
            f32_bits(isd_kv),
            f32_bits(d.qk_clip),
        ];
        if d.kv_fp8 {
            kvprep_params.push(f32_bits(d.kv_k_mul));
            kvprep_params.push(f32_bits(d.kv_v_mul));
        }
        gb.add_node(
            "gaudium_ik_kvprep",
            format!("{a}kvprep"),
            &[kraw, vraw, kx, vx, kcw, vcw, cursor],
            &[kc, vc],
            &u32_params(&kvprep_params),
        );
        // the node writes some rows of the ring or cache: kept from the compiler's persistent-output
        // reuse, in BF16 as in FP8
        gb.mark_kept(kc);
        gb.mark_kept(vc);
    }

    // relative-position bias of every head against the backward distance (reversed, padded)
    let rs3 = ik_view(gb, rs, &format!("{own}rs3"), bf, &[128, ng * t, 1]);
    let bias = if d.pieced {
        // one product per four heads
        let proj = gb.get_or_add_persistent_tensor(format!("{l}PROJ"), bf, &[128, 4 * d.bw, 2]);
        let bias = gb.get_or_add_persistent_tensor(format!("{a}bias3"), f32t, &[4 * d.bw, ng * t, 2]);
        gb.op_batch_gemm(format!("{own}bias_gemm"), rs3, proj, bias, false, true);
        bias
    } else {
        let proj = gb.get_or_add_persistent_tensor(format!("{l}PROJ"), bf, &[128, 8 * d.bw, 1]);
        let bias3 = gb.get_or_add_persistent_tensor(format!("{a}bias3"), f32t, &[8 * d.bw, ng * t, 1]);
        gb.op_batch_gemm(format!("{own}bias_gemm"), rs3, proj, bias3, false, true);
        ik_view(gb, bias3, &format!("{own}bias"), f32t, &[8 * d.bw, ng * t])
    };

    // scores, softmax numerator, values
    let scores = gb.get_or_add_persistent_tensor(format!("{a}scores"), f32t, &[c, r, b]);
    gb.op_batch_gemm(format!("{own}qk"), qb, kc, scores, false, true);
    let pm = gb.get_or_add_persistent_tensor(format!("{a}P"), kv_dt, &[c, r, b]);
    let stats = gb.add_persistent_tensor(format!("{own}stats"), f32t, &[64, 2, r, b]);
    let score_scale = if d.kv_fp8 {
        let qmul = if sliding { d.kv_q_mul_s } else { d.kv_q_mul_g };
        128f32.powf(-0.5) / (qmul * d.kv_k_mul)
    } else {
        128f32.powf(-0.5)
    };
    let mut soft_params = vec![
        t as u32,
        0,
        if sliding { d.window as u32 } else { 0 },
        u32::from(sliding),
        nchx as u32,
        d.gq as u32,
        d.boff as u32,
        f32_bits(score_scale),
    ];
    if d.kv_fp8 {
        soft_params.push(f32_bits(d.kv_p_mul));
    }
    gb.add_node(
        "gaudium_ik_softmax",
        format!("{own}softmax"),
        &[scores, bias, cursor],
        &[pm, stats],
        &u32_params(&soft_params),
    );
    let ao_part = if d.pieced {
        append_ik_values(gb, value_rows(d.nkv, d.gq), [&format!("{own}pv"), &format!("{own}ao_part")], [pm, vc], t, b)?
    } else {
        let ao_part = gb.add_persistent_tensor(format!("{own}ao_part"), f32t, &[128, r, b]);
        gb.op_batch_gemm(format!("{own}pv"), pm, vc, ao_part, false, false);
        ao_part
    };
    Ok([ao_part, stats])
}

/// The heads of the rows [`append_ik_scores`] left the sums and statistics of, over `nchx` pages.
fn append_ik_combine(gb: &mut NeutralGraph, d: &IkDims, a: &str, [ao_part, stats]: [TensorId; 2], [qx, sink]: [TensorId; 2], core: TensorId, nchx: u64) {
    let mut comb_params = vec![nchx as u32, ik_gate_off(d.nh) as u32];
    comb_params.extend(d.sink_off.map(|o| o as u32));
    if d.kv_fp8 {
        comb_params.push(f32_bits(1.0 / (d.kv_p_mul * d.kv_v_mul)));
    }
    gb.add_node(
        "gaudium_ik_combine",
        format!("{a}combine"),
        &[ao_part, stats, qx, sink],
        &[core],
        &u32_params(&comb_params),
    );
}

/// The attention of `kv` K/V heads of `queries` query heads each over values as the Direct backend stores
/// them: a row of a cache or ring holds all heads of a position, and the rows of a step share products.
/// A program without experts is one completion window, which takes no looped products.
pub(crate) fn value_rows(kv: u64, queries: u64) -> Attend {
    Attend { heads: Heads { kv, queries, width: 128 }, numbers: Numbers::Bf16, single: true }
}

/// The products `names[0]` of the probabilities `p` of `t` tokens, of `b` heads and pages, with such values
/// `v`, into `names[1]`: a row of a shared product is as wide as its heads, and holds something in its own
/// head's place alone.
fn append_ik_values(gb: &mut NeutralGraph, of: Attend, names: [&str; 2], [p, v]: [TensorId; 2], t: u64, b: u64) -> Result<TensorId, String> {
    let rows = u32::try_from(t).map_err(|_| format!("{}: {t} rows", names[0]))?;
    let y = gb.add_persistent_tensor(names[1], SynDataType::Float, &[128 * of.joint(rows), of.heads.queries * t, b]);
    gb.add_node(IK_VALUES, names[0], &[p, v], &[y], &u32_params(&[rows]));
    Ok(y)
}

/// Appends one layer application over `t` rows at positions `cursor + row`:
///
/// ```text
/// [m = mix4(previous pass's block states, its output)]                   messages (later passes)
/// h_q, h_k, h_v = mix(block states, x)       [gated by m]                attention input
/// q, gate, rel, sink = W norm(h_q);  k = W norm(h_k);  v = W norm(h_v)
/// K = clip(conv(k)),  V = norm(conv(v))                                   into the ring / cache
/// a = softmax(q K^T / sqrt(dh) + bias(rel) | sink) V;   attn = W_o (a sigmoid(gate))
/// r = conv(attn) [+ x unless the layer opens a block]                     f32 residual stream
/// h = mix(block states [+ x], r)             [gated by m]                MLP input
/// out = bf16(r + conv(experts(norm(h))))
/// ```
fn append_ik_app(
    gb: &mut NeutralGraph,
    d: &IkDims,
    io: &IkIo<'_>,
    kind: IkKind,
    t: u64,
    nch: u64,
) -> Result<TensorId, String> {
    let (l, a, hid) = (io.lpfx, io.apfx, d.hid);
    let f32t = SynDataType::Float;
    let bf = SynDataType::Bf16;
    let sliding = kind.sliding;
    let ctl = gb.get_or_add_persistent_tensor(format!("{a}ctl"), SynDataType::Int32, &[8]);
    let mix_params = u32_params(&[f32_bits(d.eps_mix()), f32_bits((hid as f32).powf(-0.5))]);

    // messages of the previous pass: one mix per query (query, key, value, MLP)
    let msgs = io.msg.as_ref().map(|(p, ph, ctlp)| {
        let q = gb.get_or_add_persistent_tensor(format!("{l}q_msg"), f32t, &[hid, 4]);
        let m = gb.add_persistent_tensor(format!("{a}msg"), f32t, &[hid, t, 4]);
        gb.add_node(
            "gaudium_ik_mix",
            format!("{a}mix_msg"),
            &[p[0], p[1], p[2], p[3], *ph, q, *ctlp],
            &[m],
            &mix_params,
        );
        m
    });

    // attention input: one mixed state (sliding) or one each for the query, key and value (global)
    let nq = if sliding { 1 } else { 3 };
    let q_attn = gb.get_or_add_persistent_tensor(format!("{l}q_attn"), f32t, &[hid, nq]);
    let ha = gb.add_persistent_tensor(format!("{a}ha"), f32t, &[hid, t, nq]);
    gb.add_node(
        "gaudium_ik_mix",
        format!("{a}mix_attn"),
        &[
            io.states[0],
            io.states[1],
            io.states[2],
            io.states[3],
            io.x_in,
            q_attn,
            ctl,
        ],
        &[ha],
        &mix_params,
    );
    let mut xin = [TensorId(0); 3];
    for (j, which) in ["q", "k", "v"].into_iter().enumerate() {
        let jh = if sliding { 0 } else { j as u32 };
        if j > 0 && sliding && msgs.is_none() {
            // a sliding layer without messages projects all three from one normed row
            xin[j] = xin[0];
            continue;
        }
        let (src, js) = match msgs {
            Some(m) => (append_ik_gate(gb, d, io, which, ha, jh, m, j as u32, t), 0),
            None => (ha, jh),
        };
        let w = gb.get_or_add_persistent_tensor(format!("{l}w_{which}"), bf, &[hid]);
        let y = gb.add_persistent_tensor(format!("{a}x{which}"), bf, &[hid, t]);
        gb.add_node(
            "gaudium_ik_norm",
            format!("{a}norm_{which}"),
            &[src, w],
            &[y],
            &u32_params(&[js, f32_bits(d.eps)]),
        );
        xin[j] = y;
    }

    // projections
    let kxw = d.kxw(sliding);
    let qx = ik_attn_linear(gb, xin[0], &format!("{l}W_qx"), hid, d.qw, t, &format!("{a}qx"));
    let sink = match d.sink_off {
        Some(_) => qx,
        None => ik_linear(gb, xin[0], &format!("{l}W_sink"), hid, d.nh, t, &format!("{a}sink")),
    };
    let kx = ik_attn_linear(gb, xin[1], &format!("{l}W_kx"), hid, kxw, t, &format!("{a}kx"));
    let vx = ik_attn_linear(gb, xin[2], &format!("{l}W_vx"), hid, kxw, t, &format!("{a}vx"));

    // The rows of the lanes: each has caches, rings and histories of its own. The products of the
    // weights take the rows of all of them.
    let lanes = io.cursors.len();
    let own = t / lanes as u64;
    if lanes == 0 || own * lanes as u64 != t {
        return Err(format!("{t} rows are no equal parts of {lanes} lanes"));
    }
    let [qx_s, kx_s, vx_s] = [(qx, d.qw, "qx"), (kx, kxw, "kx"), (vx, kxw, "vx")]
        .map(|(x, w, n)| ik_lane_rows(gb, x, bf, w, own, lanes, &format!("{a}{n}")));
    // (the sink may be a part of the queries' product)
    let sink_s = match d.sink_off {
        Some(_) => qx_s.clone(),
        None => ik_lane_rows(gb, sink, bf, d.nh, own, lanes, &format!("{a}sink")),
    };
    let mut cores = Vec::with_capacity(lanes);
    for (j, &cursor) in io.cursors.iter().enumerate() {
        let a = &ik_lane_pfx(lanes, j, io.apfx);
        let rows = [qx_s[j], sink_s[j], kx_s[j], vx_s[j]];
        cores.push(match io.second_half {
            Some(second) if lanes == 1 && !sliding => append_ik_attention_halved(gb, d, l, a, rows, [cursor, second], io.tau, own, nch)?,
            _ => append_ik_attention(gb, d, l, a, rows, cursor, io.tau, sliding, own, nch, lanes)?,
        });
    }
    let core = ik_lanes_joined(gb, &cores, bf, ik_heads_width(d.nh), t, &format!("{a}core"));
    let attn = ik_attn_linear(gb, core, &format!("{l}W_o"), ik_heads_width(d.nh), hid, t, &format!("{a}attn"));

    // convolution over the attention output, and the f32 residual stream
    let isd = ((d.taps + 1) as f32).powf(-0.5);
    let attn_s = ik_lane_rows(gb, attn, bf, hid, own, lanes, &format!("{a}attn"));
    let x_in_s = ik_lane_rows(gb, io.x_in, bf, hid, own, lanes, &format!("{a}x_in"));
    let mut parts = Vec::with_capacity(lanes);
    for (j, &cursor) in io.cursors.iter().enumerate() {
        let a = ik_lane_pfx(lanes, j, io.apfx);
        let araw = gb.get_or_add_persistent_tensor(format!("{a}araw"), bf, &[hid, d.hist]);
        gb.add_node("gaudium_ik_save", format!("{a}save_a"), &[attn_s[j], cursor], &[araw], &u32_params(&[0]));
        let acw = gb.get_or_add_persistent_tensor(format!("{l}acw"), f32t, &[hid, d.taps]);
        let resid = ik_lane_part(gb, lanes, &format!("{a}resid"), f32t, &[hid, own]);
        gb.add_node(
            "gaudium_ik_conv",
            format!("{a}conv_a"),
            &[araw, acw, x_in_s[j], ctl, cursor],
            &[resid],
            &u32_params(&[0, f32_bits(isd)]),
        );
        parts.push(resid);
    }
    let resid = ik_lanes_joined(gb, &parts, f32t, hid, t, &format!("{a}resid"));

    // MLP input
    let q_mlp = gb.get_or_add_persistent_tensor(format!("{l}q_mlp"), f32t, &[hid, 1]);
    let hm = gb.add_persistent_tensor(format!("{a}hm"), f32t, &[hid, t, 1]);
    gb.add_node(
        "gaudium_ik_mix",
        format!("{a}mix_mlp"),
        &[
            io.states[0],
            io.states[1],
            io.states[2],
            io.states[3],
            resid,
            q_mlp,
            ctl,
            io.x_in,
        ],
        &[hm],
        &mix_params,
    );
    let hsrc = match msgs {
        Some(m) => append_ik_gate(gb, d, io, "mlp", hm, 0, m, 3, t),
        None => hm,
    };
    let w_mlp = gb.get_or_add_persistent_tensor(format!("{l}w_mlp"), bf, &[hid]);
    let h2 = gb.add_persistent_tensor(format!("{a}h2"), bf, &[hid, t]);
    gb.add_node(
        "gaudium_ik_norm",
        format!("{a}norm_mlp"),
        &[hsrc, w_mlp],
        &[h2],
        &u32_params(&[0, f32_bits(d.eps)]),
    );

    // router and experts: routed W4/W8 kernels when active, dense-masked BF16 fallback otherwise
    let rl = ik_linear(gb, h2, &format!("{l}W_router"), hid, d.ne, t, &format!("{a}rl"));
    let rb = gb.get_or_add_persistent_tensor(format!("{l}rb"), f32t, &[d.ne]);
    let mo = if d.pieced {
        append_ik_pieced_experts(gb, d, io, h2, rl, rb, t)?
    } else if let (Some(fmt), true) = (kind.expert_fmt, io.dense_experts) {
        append_ik_dense_experts(gb, d, io, fmt, h2, rl, rb, t)?
    } else if let Some(fmt) = kind.expert_fmt {
        let i32t = SynDataType::Int32;
        let i8t = SynDataType::Int8;
        let u8t = SynDataType::Uint8;
        let f16t = SynDataType::Fp16;
        let is_w8 = matches!(fmt, packer::IkExpertFmt::W8);
        let gu_tiles = crate::verified::ikr_gu_tiles(d.ef);
        let dn_tiles = crate::verified::ikr_dn_tiles(hid);
        let gu_ext = packer::routed_layer_extents(fmt, hid, gu_tiles, d.ne)?;
        let dn_ext = packer::routed_layer_extents(fmt, d.ef, dn_tiles, d.ne)?;
        let rids = gb.add_persistent_tensor(format!("{a}rids"), i32t, &[d.ek, t]);
        let rw = gb.add_persistent_tensor(format!("{a}rw"), f32t, &[d.ek, t]);
        gb.add_node(
            "gaudium_ik_route_r",
            format!("{a}route"),
            &[rl, rb],
            &[rids, rw],
            &u32_params(&[d.ek as u32, f32_bits(d.route_scale)]),
        );
        let plan_len = align_up(
            crate::verified::ikr_plan_len(d.ek, t)
                .ok_or_else(|| "ikr_plan_len overflow".to_string())?,
            64,
        );
        let plan = gb.add_persistent_tensor(format!("{a}plan"), i32t, &[plan_len]);
        gb.add_node(
            "gaudium_ik_w4_plan",
            format!("{a}plan_node"),
            &[rids],
            &[plan],
            &u32_params(&[d.ne as u32]),
        );
        let xq = gb.add_persistent_tensor(
            format!("{a}exq"),
            i8t,
            &[256, crate::verified::ik_f8_row_scales(hid), t],
        );
        let xs = gb.add_persistent_tensor(format!("{a}exs"), f32t, &[64, gu_ext.nblk, t]);
        gb.add_node(
            if is_w8 {
                "gaudium_ik_w8_q8"
            } else {
                "gaudium_ik_w4_q8"
            },
            format!("{a}q8"),
            &[h2],
            &[xq, xs],
            &[],
        );
        let w13_c = gb.get_or_add_persistent_tensor(
            format!("{l}W13_c"),
            if is_w8 { i8t } else { u8t },
            &gu_ext.code_dims,
        );
        let w13_s = gb.get_or_add_persistent_tensor(
            format!("{l}W13_s"),
            f16t,
            &gu_ext.scale_dims,
        );
        let w2_c = gb.get_or_add_persistent_tensor(
            format!("{l}W2_c"),
            if is_w8 { i8t } else { u8t },
            &dn_ext.code_dims,
        );
        let w2_s = gb.get_or_add_persistent_tensor(
            format!("{l}W2_s"),
            f16t,
            &dn_ext.scale_dims,
        );
        let hq = gb.add_persistent_tensor(format!("{a}hq"), i8t, &[256, d.ef / 16, d.ek, t]);
        let hs = gb.add_persistent_tensor(format!("{a}hs"), f32t, &[64, dn_ext.nblk, d.ek, t]);
        let my = gb.add_persistent_tensor(format!("{a}my"), f32t, &[hid, d.ek, t]);
        if is_w8 {
            gb.add_node(
                "gaudium_ik_w8_gu",
                format!("{a}gu"),
                &[xq, xs, plan, w13_c, w13_s],
                &[hq, hs],
                &u32_params(&[f32_bits(d.gate_cap), f32_bits(d.up_cap)]),
            );
            gb.add_node(
                "gaudium_ik_w8_dn",
                format!("{a}dn"),
                &[hq, hs, plan, w2_c, w2_s],
                &[my],
                &[],
            );
        } else {
            let lut = gb.get_or_add_persistent_tensor("ik_nvfp4_lut", i8t, &[256]);
            gb.add_node(
                "gaudium_ik_w4_gu",
                format!("{a}gu"),
                &[xq, xs, plan, w13_c, w13_s, lut],
                &[hq, hs],
                &u32_params(&[f32_bits(d.gate_cap), f32_bits(d.up_cap)]),
            );
            gb.add_node(
                "gaudium_ik_w4_dn",
                format!("{a}dn"),
                &[hq, hs, plan, w2_c, w2_s, lut],
                &[my],
                &[],
            );
        }
        let mo = gb.add_persistent_tensor(format!("{a}mo"), bf, &[hid, t]);
        gb.add_node(
            "gaudium_ik_w4_comb",
            format!("{a}comb"),
            &[my, rw],
            &[mo],
            &u32_params(&[d.ek as u32]),
        );
        mo
    } else {
        let wide = crate::verified::ikh_stack(d.ef, d.ne)
            .ok_or_else(|| format!("dense expert width {} * {} overflows u64", d.ne, d.ef))?;
        let wd2 = gb.add_persistent_tensor(format!("{a}wd2"), f32t, &[d.ne / 2, 2, t]);
        gb.add_node(
            "gaudium_ik_route",
            format!("{a}route"),
            &[rl, rb],
            &[wd2],
            &u32_params(&[d.ek as u32, f32_bits(d.route_scale)]),
        );
        let g = ik_linear(gb, h2, &format!("{l}W_gate"), hid, wide, t, &format!("{a}g"));
        let u = ik_linear(gb, h2, &format!("{l}W_up"), hid, wide, t, &format!("{a}u"));
        let act = gb.add_persistent_tensor(format!("{a}act"), bf, &[wide, t]);
        gb.add_node(
            "gaudium_ik_moe_act",
            format!("{a}moe_act"),
            &[g, u, wd2],
            &[act],
            &u32_params(&[d.ef as u32, f32_bits(d.gate_cap), f32_bits(d.up_cap)]),
        );
        ik_linear(gb, act, &format!("{l}W_down"), wide, hid, t, &format!("{a}mo"))
    };

    // convolution over the expert output and the layer's output
    let mo_s = ik_lane_rows(gb, mo, bf, hid, own, lanes, &format!("{a}mo"));
    let mut outs = Vec::with_capacity(lanes);
    for (j, &cursor) in io.cursors.iter().enumerate() {
        let a = ik_lane_pfx(lanes, j, io.apfx);
        let mraw = gb.get_or_add_persistent_tensor(format!("{a}mraw"), bf, &[hid, d.hist]);
        gb.add_node("gaudium_ik_save", format!("{a}save_m"), &[mo_s[j], cursor], &[mraw], &u32_params(&[0]));
        let mcw = gb.get_or_add_persistent_tensor(format!("{l}mcw"), f32t, &[hid, d.taps]);
        let out = ik_lane_part(gb, lanes, &format!("{a}out"), bf, &[hid, own]);
        gb.add_node(
            "gaudium_ik_conv",
            format!("{a}conv_m"),
            &[mraw, mcw, parts[j], cursor],
            &[out],
            &u32_params(&[0, f32_bits(isd)]),
        );
        outs.push(out);
    }
    Ok(ik_lanes_joined(gb, &outs, bf, hid, t, &format!("{a}out")))
}

/// The experts as one node: the pass of `direct_experts::pieces` over the layer's expanded banks.
/// A step and a prompt tile of any width build the same one, so they compute the same bits.
fn append_ik_pieced_experts(
    gb: &mut NeutralGraph,
    d: &IkDims,
    io: &IkIo<'_>,
    h2: TensorId,
    rl: TensorId,
    rb: TensorId,
    t: u64,
) -> Result<TensorId, String> {
    use super::direct_experts::pieces::PIECES;
    let (l, a) = (io.lpfx, io.apfx);
    let (bf, f32t, i32t) = (SynDataType::Bf16, SynDataType::Float, SynDataType::Int32);
    let scratch = d.pieces()?.pass(t).map_err(|e| e.to_string())?.scratch();
    let rids = gb.add_persistent_tensor(format!("{a}rids"), i32t, &[d.ek, t]);
    let rw = gb.add_persistent_tensor(format!("{a}rw"), f32t, &[d.ek, t]);
    gb.add_node(
        "gaudium_ik_route_r",
        format!("{a}route"),
        &[rl, rb],
        &[rids, rw],
        &u32_params(&[d.ek as u32, f32_bits(d.route_scale)]),
    );
    let p = u64::from(PIECES);
    let kind = if d.fp8_banks { SynDataType::Fp8_143 } else { bf };
    let w12 = gb.get_or_add_persistent_tensor(format!("{l}{IK_BANK_GU}"), kind, &[2 * d.ef / p, d.hid, d.ne, p]);
    let w3 = gb.get_or_add_persistent_tensor(format!("{l}{IK_BANK_DN}"), kind, &[d.hid / p, d.ef, d.ne, p]);
    let mut inputs = vec![h2, rids, rw, w12, w3];
    if d.fp8_banks {
        for (bank, columns) in [(IK_BANK_GU, 2 * d.ef), (IK_BANK_DN, d.hid)] {
            inputs.push(gb.get_or_add_persistent_tensor(format!("{l}{bank}{IK_BANK_SCALE}"), bf, &[columns / p, d.ne, p]));
        }
    }
    let mo = gb.add_persistent_tensor(format!("{a}mo"), bf, &[d.hid, t]);
    let own = gb.add_persistent_tensor(format!("{a}exs"), SynDataType::Int8, &[scratch]);
    gb.add_node(
        IK_EXPERTS,
        format!("{a}experts"),
        &inputs,
        &[mo, own],
        &u32_params(&[f32_bits(d.gate_cap), f32_bits(d.up_cap)]),
    );
    Ok(mo)
}

/// The routed pass's node and the banks it reads: every expert's gate-up and down matrix, BF16 or
/// FP8 codes with their column scales (the bank's name and [`IK_BANK_SCALE`]).
const IK_EXPERTS: &str = "gaudium_ik_experts";
/// The value products of an application whose cache rows hold every head ([`IkDims::values`]).
const IK_VALUES: &str = "gaudium_ik_values";
const IK_BANK_GU: &str = "EW12";
const IK_BANK_DN: &str = "EW3";
const IK_BANK_SCALE: &str = "s";

/// The routed experts of a prefill tile in their dense form: the layer's packed code and scale pools
/// expand to BF16 gate, up and down matrices of every expert (`gaudium_ik_deq_*`, in the channel
/// "pair order" the expansion keeps for gate, up and the down product's input rows alike), the
/// matrix engine runs every expert for every row, and the dense-masked activation applies the
/// routing (zero for an unselected expert). The weights read are the ones the routed kernels read.
#[allow(clippy::too_many_arguments)]
fn append_ik_dense_experts(
    gb: &mut NeutralGraph,
    d: &IkDims,
    io: &IkIo<'_>,
    fmt: packer::IkExpertFmt,
    h2: TensorId,
    rl: TensorId,
    rb: TensorId,
    t: u64,
) -> Result<TensorId, String> {
    let (l, a, hid) = (io.lpfx, io.apfx, d.hid);
    let (bf, f32t) = (SynDataType::Bf16, SynDataType::Float);
    let is_w8 = matches!(fmt, packer::IkExpertFmt::W8);
    let codes_t = if is_w8 { SynDataType::Int8 } else { SynDataType::Uint8 };
    let gu_ext = packer::routed_layer_extents(fmt, hid, crate::verified::ikr_gu_tiles(d.ef), d.ne)?;
    let dn_ext = packer::routed_layer_extents(fmt, d.ef, crate::verified::ikr_dn_tiles(hid), d.ne)?;
    let wide = crate::verified::ikh_stack(d.ef, d.ne)
        .ok_or_else(|| format!("dense expert width {} * {} overflows u64", d.ne, d.ef))?;
    let wd2 = gb.add_persistent_tensor(format!("{a}wd2"), f32t, &[d.ne / 2, 2, t]);
    gb.add_node(
        "gaudium_ik_route",
        format!("{a}route"),
        &[rl, rb],
        &[wd2],
        &u32_params(&[d.ek as u32, f32_bits(d.route_scale)]),
    );
    let w13_c = gb.get_or_add_persistent_tensor(format!("{l}W13_c"), codes_t, &gu_ext.code_dims);
    let w13_s = gb.get_or_add_persistent_tensor(format!("{l}W13_s"), SynDataType::Fp16, &gu_ext.scale_dims);
    let w2_c = gb.get_or_add_persistent_tensor(format!("{l}W2_c"), codes_t, &dn_ext.code_dims);
    let w2_s = gb.get_or_add_persistent_tensor(format!("{l}W2_s"), SynDataType::Fp16, &dn_ext.scale_dims);
    let (mut gu_in, mut dn_in) = (vec![w13_c, w13_s], vec![w2_c, w2_s]);
    if !is_w8 {
        let lut = gb.get_or_add_persistent_tensor("ik_nvfp4_lut", SynDataType::Int8, &[256]);
        gu_in.push(lut);
        dn_in.push(lut);
    }
    // the expanded matrices: `{n, k}` with n fastest, so each product is `y {n, t} = x {k, t} . W`
    let wg = gb.add_persistent_tensor(format!("{a}dq_g"), bf, &[wide, hid]);
    let wu = gb.add_persistent_tensor(format!("{a}dq_u"), bf, &[wide, hid]);
    let w2 = gb.add_persistent_tensor(format!("{a}dq_d"), bf, &[hid, wide]);
    let ef = u32_params(&[d.ef as u32]);
    let (gu_guid, dn_guid) = if is_w8 {
        ("gaudium_ik_deq_w8_gu", "gaudium_ik_deq_w8_dn")
    } else {
        ("gaudium_ik_deq_w4_gu", "gaudium_ik_deq_w4_dn")
    };
    gb.add_node(gu_guid, format!("{a}dq_gu"), &gu_in, &[wg, wu], &ef);
    let g = gb.add_persistent_tensor(format!("{a}g"), bf, &[wide, t]);
    let u = gb.add_persistent_tensor(format!("{a}u"), bf, &[wide, t]);
    gb.op_gemm(format!("{a}g_gemm"), h2, wg, g, false, false);
    gb.op_gemm(format!("{a}u_gemm"), h2, wu, u, false, false);
    // after the gate and up products in node order: the down expansion can run on the vector
    // cores while the matrix engine computes them
    gb.add_node(dn_guid, format!("{a}dq_dn"), &dn_in, &[w2], &ef);
    let act = gb.add_persistent_tensor(format!("{a}act"), bf, &[wide, t]);
    gb.add_node(
        "gaudium_ik_moe_act",
        format!("{a}moe_act"),
        &[g, u, wd2],
        &[act],
        &u32_params(&[d.ef as u32, f32_bits(d.gate_cap), f32_bits(d.up_cap)]),
    );
    let mo = gb.add_persistent_tensor(format!("{a}mo"), bf, &[hid, t]);
    gb.op_gemm(format!("{a}mo_gemm"), act, w2, mo, false, false);
    Ok(mo)
}

impl IkDims {
    /// `eps` of the unweighted norm inside the block-residual mixes.
    fn eps_mix(&self) -> f32 {
        1.0e-6
    }
}

/// Appends the normed embedding gather: `x0 = norm(table[id])`.
fn append_ik_embed(gb: &mut NeutralGraph, d: &IkDims, ids: &[TensorId], t: u64) -> TensorId {
    let bf = SynDataType::Bf16;
    let table = gb.get_or_add_persistent_tensor("embed", bf, &[d.hid, d.vocab_in]);
    let w = gb.get_or_add_persistent_tensor("w_embed", bf, &[d.hid]);
    let lanes = ids.len();
    let parts: Vec<TensorId> = (0..lanes).map(|j| ik_lane_part(gb, lanes, &ik_lane_pfx(lanes, j, "x0g"), bf, &[d.hid, t / lanes as u64])).collect();
    let x0 = gb.add_persistent_tensor("x0", bf, &[d.hid, t]);
    for (j, (&ids, &part)) in ids.iter().zip(&parts).enumerate() {
        gb.op_gather_bf16(if j == 0 { "embed_gather".into() } else { format!("embed_gather_s{j}") }, table, ids, part, 1);
    }
    let e = ik_lanes_joined(gb, &parts, bf, d.hid, t, "x0g");
    gb.add_node(
        "gaudium_ga_rmsnorm",
        "embed_norm",
        &[e, w],
        &[x0],
        &d.eps.to_le_bytes(),
    );
    x0
}

/// Appends the final mix of the block states and the last layer's output, and the final norm.
fn append_ik_final(
    gb: &mut NeutralGraph,
    d: &IkDims,
    states: [TensorId; 4],
    x: TensorId,
    t: u64,
) -> TensorId {
    let f32t = SynDataType::Float;
    let bf = SynDataType::Bf16;
    let ctl = gb.get_or_add_persistent_tensor("ctl_fin", SynDataType::Int32, &[8]);
    let q = gb.get_or_add_persistent_tensor("q_fin", f32t, &[d.hid, 1]);
    let hf = gb.add_persistent_tensor("hf", f32t, &[d.hid, t, 1]);
    gb.add_node(
        "gaudium_ik_mix",
        "mix_fin",
        &[states[0], states[1], states[2], states[3], x, q, ctl],
        &[hf],
        &u32_params(&[f32_bits(d.eps_mix()), f32_bits((d.hid as f32).powf(-0.5))]),
    );
    let w = gb.get_or_add_persistent_tensor("w_final", bf, &[d.hid]);
    let h = gb.add_persistent_tensor("h_final", bf, &[d.hid, t]);
    gb.add_node(
        "gaudium_ik_norm",
        "norm_fin",
        &[hf, w],
        &[h],
        &u32_params(&[0, f32_bits(d.eps)]),
    );
    h
}

/// Appends the readout: logits over the padded unembedding and the arg-max over the rows the
/// model can emit. (The logit soft cap is monotonic: the greedy token needs no cap; a sampled
/// request uses [`append_ik_head_samp`].)
fn append_ik_head(gb: &mut NeutralGraph, d: &IkDims, h_final: TensorId, t: u64) -> (TensorId, TensorId) {
    let logits = ik_linear(gb, h_final, "W_head", d.hid, d.vocab_pad, t, "logits");
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, t]);
    gb.add_node(
        "gaudium_ik_argmax",
        "argmax",
        &[logits],
        &[tokens],
        &u32_params(&[d.vocab_out as u32]),
    );
    (logits, tokens)
}

/// On-card softcap + Gumbel-max readout: masks `[vocab_out..vocab_pad)` to `-MAX_BF16` and
/// samples row `r` at sequence index `base[0] + off + r` (`role = 0`).
fn append_ik_head_samp(
    gb: &mut NeutralGraph,
    d: &IkDims,
    h_final: TensorId,
    t: u64,
    base: TensorId,
    off: u32,
) -> (TensorId, TensorId) {
    let logits = ik_linear(gb, h_final, "W_head", d.hid, d.vocab_pad, t, "logits");
    let logits_cap = gb.add_intermediate("logits_cap", SynDataType::Bf16, &[d.vocab_pad, t]);
    gb.add_node(
        "gaudium_ik_softcap",
        "softcap",
        &[logits],
        &[logits_cap],
        &u32_params(&[f32_bits(d.logit_softcap), d.vocab_out as u32]),
    );
    let at = crate::engine::sampler::SamplerAt { base, off, role: 0 };
    let tokens = crate::engine::sampler::append_sampler(gb, logits_cap, d.vocab_pad, t, &at, "tokens");
    (logits, tokens)
}

/// Picks the four state inputs of a mix: the given tensors, padded with `fill`.
fn four(states: &[TensorId], fill: TensorId) -> [TensorId; 4] {
    let mut out = [fill; 4];
    for (o, s) in out.iter_mut().zip(states) {
        *o = *s;
    }
    out
}

/// Neutral fallible monolithic decode step builder (`crate::graph::GraphBuilder`).
pub(crate) fn try_build_step_graph_ir(
    d: &IkDims,
    lmax: u64,
    nch: u64,
    t: u64,
    elf_hashes: &[(String, String)],
) -> Result<NeutralGraph, String> {
    try_build_step_graph_inner(d, lmax, nch, t, elf_hashes, false, 1)
}

/// Fallible monolithic decode step builder (`try_*` avoids panicking on unvalidated dims).
pub fn try_build_step_graph(
    d: &IkDims,
    lmax: u64,
    nch: u64,
    t: u64,
    elf_hashes: &[(String, String)],
) -> Result<GraphBuilder, String> {
    try_build_step_graph_ir(d, lmax, nch, t, elf_hashes).map(Into::into)
}

/// The step of `lanes` streams with `t` rows each. What a stream alone has is named with its place
/// (`s0_A7_kring`, `s0_ids`, `s0_cursor`); the rows of the other tensors are the streams' behind one
/// another. The nodes over them are those of one stream's step, so its rows get the same bits.
pub(crate) fn try_build_lanes_step_graph(d: &IkDims, lmax: u64, nch: u64, t: u64, lanes: usize) -> Result<NeutralGraph, String> {
    try_build_step_graph_inner(d, lmax, nch, t, &[], false, lanes)
}

/// Fallible coupled on-card sampled variant (`try_*`).
pub fn try_build_step_graph_samp(
    d: &IkDims,
    lmax: u64,
    nch: u64,
    t: u64,
    elf_hashes: &[(String, String)],
) -> Result<GraphBuilder, String> {
    try_build_step_graph_inner(d, lmax, nch, t, elf_hashes, true, 1).map(Into::into)
}

/// Monolithic decode step `g_ik_step_T{t}_C{nch}`: embedding, every layer application, the final
/// mix and norm, the readout. `nch`: chunks of the global caches the step reads (its bucket).
pub fn build_step_graph(
    d: &IkDims,
    lmax: u64,
    nch: u64,
    t: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    try_build_step_graph(d, lmax, nch, t, elf_hashes).expect("valid Inkling 2 step graph")
}

/// Coupled on-card sampled variant `g_ik_sstep{tag}_T{t}_C{nch}_A{n_apps}`: identical trunk with
/// `gaudium_ik_softcap` + `engine::sampler` instead of arg-max.
pub fn build_step_graph_samp(
    d: &IkDims,
    lmax: u64,
    nch: u64,
    t: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    try_build_step_graph_samp(d, lmax, nch, t, elf_hashes)
        .expect("valid Inkling 2 sampled step graph")
}

fn try_build_step_graph_inner(
    d: &IkDims,
    lmax: u64,
    nch: u64,
    t: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
    lanes: usize,
) -> Result<NeutralGraph, String> {
    if lanes == 0 || (sampled && lanes > 1) {
        return Err("a step of no lanes, or one that samples for several".into());
    }
    let mut gb = ik_graph_for_ir(
        d,
        format!(
            "g_ik_{}{}{}_T{t}_C{nch}_A{}",
            if sampled { "sstep" } else { "step" },
            d.step_tag(),
            if lanes > 1 { format!("_B{lanes}") } else { String::new() },
            d.n_apps
        ),
        elf_hashes,
    );
    let mut ids = Vec::with_capacity(lanes);
    let mut cursors = Vec::with_capacity(lanes);
    for j in 0..lanes {
        ids.push(gb.add_persistent_tensor(ik_lane_pfx(lanes, j, "ids"), SynDataType::Int32, &[t]));
        cursors.push(gb.add_persistent_tensor(ik_lane_pfx(lanes, j, "cursor"), SynDataType::Int32, &[1]));
    }
    let cursor = cursors[0];
    // (from here on the rows of all lanes)
    let t = t * lanes as u64;
    let tau = gb.get_or_add_persistent_tensor("tau", SynDataType::Float, &[lmax]);
    let x0 = append_ik_embed(&mut gb, d, &ids, t);
    let mut src = vec![x0];
    let ctl_msg = d
        .run_apps()
        .iter()
        .any(|a| a.msgs)
        .then(|| gb.get_or_add_persistent_tensor("ctl_msg", SynDataType::Int32, &[8]));
    for app in d.run_apps() {
        let w = &d.wires[app.index];
        let x_in = src[w.x_in];
        let st: Vec<TensorId> = w.attn_states.iter().map(|&s| src[s]).collect();
        let msg = match (app.msgs, w.msg_prev) {
            (true, Some(prev)) => {
                let ms: Vec<TensorId> = w.msg_states.iter().map(|&s| src[s]).collect();
                Some((
                    four(&ms, src[prev]),
                    src[prev],
                    ctl_msg.ok_or_else(|| "missing ctl_msg tensor".to_string())?,
                ))
            }
            _ => None,
        };
        let lpfx = format!("L{}_", app.layer);
        let apfx = format!("A{}_", app.index);
        let io = IkIo {
            lpfx: &lpfx,
            apfx: &apfx,
            x_in,
            states: four(&st, x_in),
            msg,
            cursors: &cursors,
            second_half: None,
            tau,
            // a step (decode, verify) runs few rows: the routed kernels
            dense_experts: false,
        };
        let kind = IkKind {
            sliding: app.sliding,
            msgs: app.msgs,
            expert_fmt: d.routed.then(|| d.layer_fmt[app.layer]),
        };
        let out = append_ik_app(&mut gb, d, &io, kind, t, nch)?;
        src.push(out);
    }
    let last = *src.last().ok_or_else(|| "at least the embedding".to_string())?;
    let fin: Vec<TensorId> = d.fin_states().iter().map(|&s| src[s]).collect();
    let h_final = append_ik_final(&mut gb, d, four(&fin, last), last, t);
    if sampled {
        let _ = append_ik_head_samp(&mut gb, d, h_final, t, cursor, 0);
    } else {
        let _ = append_ik_head(&mut gb, d, h_final, t);
    }
    Ok(gb)
}

/// Neutral prefill tile front end `g_ik_embed_T{t}`: `ids {t}` -> `x0 {hid, t}`.
pub(crate) fn build_embed_graph_ir(d: &IkDims, t: u64, elf_hashes: &[(String, String)]) -> NeutralGraph {
    let mut gb = ik_graph_ir(format!("g_ik_embed_T{t}"), elf_hashes);
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[t]);
    let _ = append_ik_embed(&mut gb, d, &[ids], t);
    gb
}

/// Prefill tile front end `g_ik_embed_T{t}`: `ids {t}` -> `x0 {hid, t}`.
pub fn build_embed_graph(d: &IkDims, t: u64, elf_hashes: &[(String, String)]) -> GraphBuilder {
    build_embed_graph_ir(d, t, elf_hashes).into()
}

/// The first position of the second half of a prompt tile whose attention runs in halves.
pub(crate) const SECOND_HALF: &str = "cursor_half";

/// Neutral fallible generic single-application prefill graph builder.
pub(crate) fn try_build_app_graph_ir(
    d: &IkDims,
    kind: IkKind,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> Result<NeutralGraph, String> {
    let mut name = if kind.sliding {
        format!("g_ik_{}_T{t}", kind.tag())
    } else {
        format!("g_ik_{}_T{t}_C{nch}", kind.tag())
    };
    let dense_experts = kind.expert_fmt.is_some() && ik_dense_prefill(d.routed, t);
    if dense_experts {
        name.push_str("_DQ");
    }
    if d.fp8 {
        name.push_str("_F8");
    }
    if d.kv_fp8 {
        name.push_str("_KV8");
    }
    let mut gb = ik_graph_for_ir(d, name, elf_hashes);
    let bf = SynDataType::Bf16;
    let x_in = gb.add_persistent_tensor("x_in", bf, &[d.hid, t]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let second_half = (!kind.sliding && d.halved(t, nch)).then(|| gb.add_persistent_tensor(SECOND_HALF, SynDataType::Int32, &[1]));
    let tau = gb.get_or_add_persistent_tensor("tau", SynDataType::Float, &[lmax]);
    let mut states = [x_in; 4];
    for (i, s) in states.iter_mut().enumerate() {
        *s = gb.add_persistent_tensor(format!("S{i}"), bf, &[d.hid, t]);
    }
    let msg = kind.msgs.then(|| {
        let mut p = [x_in; 4];
        for (i, s) in p.iter_mut().enumerate() {
            *s = gb.add_persistent_tensor(format!("P{i}"), bf, &[d.hid, t]);
        }
        let ph = gb.add_persistent_tensor("ph", bf, &[d.hid, t]);
        let ctlp = gb.get_or_add_persistent_tensor("ctl_msg", SynDataType::Int32, &[8]);
        (p, ph, ctlp)
    });
    let io = IkIo {
        lpfx: "L_",
        apfx: "A_",
        x_in,
        states,
        msg,
        cursors: &[cursor],
        second_half,
        tau,
        dense_experts,
    };
    let _ = append_ik_app(&mut gb, d, &io, kind, t, nch)?;
    Ok(gb)
}

/// Fallible generic single-application prefill recipe builder (`try_*`).
pub fn try_build_app_graph(
    d: &IkDims,
    kind: IkKind,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> Result<GraphBuilder, String> {
    try_build_app_graph_ir(d, kind, t, lmax, nch, elf_hashes).map(Into::into)
}

/// Generic single-application prefill recipe of one kind: `g_ik_<kind>_T{t}[_C{nch}]`.
/// Inputs under generic names: `x_in`, the block states `S0..S3`, for a kind with messages the
/// sources `P0..P3`, `ph` and `ctl_msg`; the layer's weights `L_*`; the application's state and
/// control words `A_*`. Output `A_out`.
pub fn build_app_graph(
    d: &IkDims,
    kind: IkKind,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    try_build_app_graph(d, kind, t, lmax, nch, elf_hashes)
        .expect("valid Inkling 2 application graph")
}

/// Neutral final mix and norm over a prefill tile `g_ik_final_T{t}`.
pub(crate) fn build_final_graph_ir(d: &IkDims, t: u64, elf_hashes: &[(String, String)]) -> NeutralGraph {
    let mut gb = ik_graph_ir(format!("g_ik_final_T{t}"), elf_hashes);
    let bf = SynDataType::Bf16;
    let x_in = gb.add_persistent_tensor("x_in", bf, &[d.hid, t]);
    let mut states = [x_in; 4];
    for (i, s) in states.iter_mut().enumerate() {
        *s = gb.add_persistent_tensor(format!("S{i}"), bf, &[d.hid, t]);
    }
    let _ = append_ik_final(&mut gb, d, states, x_in, t);
    gb
}

/// Final mix and norm over a prefill tile `g_ik_final_T{t}`: the block states `S0..S3` and the
/// last layer's output `x_in` -> `h_final {hid, t}`.
pub fn build_final_graph(d: &IkDims, t: u64, elf_hashes: &[(String, String)]) -> GraphBuilder {
    build_final_graph_ir(d, t, elf_hashes).into()
}

/// Neutral one-row readout `g_ik_head_T1`: `h_in {hid, 1}` -> `logits`, `tokens`.
pub(crate) fn build_head_graph_ir(d: &IkDims, elf_hashes: &[(String, String)]) -> NeutralGraph {
    let mut gb = ik_graph_ir("g_ik_head_T1".into(), elf_hashes);
    let h_in = gb.add_persistent_tensor("h_in", SynDataType::Bf16, &[d.hid, 1]);
    let _ = append_ik_head(&mut gb, d, h_in, 1);
    gb
}

/// One-row readout `g_ik_head_T1`: `h_in {hid, 1}` (a final-norm row) -> `logits`, `tokens`.
pub fn build_head_graph(d: &IkDims, elf_hashes: &[(String, String)]) -> GraphBuilder {
    build_head_graph_ir(d, elf_hashes).into()
}

/// One-row sampled readout `g_ik_shead_T1`: applies logit softcap and samples at `samp_pos0[0]`.
pub fn build_head_graph_samp(d: &IkDims, elf_hashes: &[(String, String)]) -> GraphBuilder {
    let mut gb = ik_graph("g_ik_shead_T1".into(), elf_hashes);
    let h_in = gb.add_persistent_tensor("h_in", SynDataType::Bf16, &[d.hid, 1]);
    let pos0 = gb.get_or_add_persistent_tensor(
        crate::engine::sampler::SAMP_POS0,
        SynDataType::Int32,
        &[1],
    );
    let _ = append_ik_head_samp(&mut gb, d, h_in, 1, pos0, 0);
    gb
}

// ----------------------------------------------------------------------------
// Tensor roles (which arena a graph tensor's buffer belongs to)
// ----------------------------------------------------------------------------

const GLOBAL_WEIGHTS: &[&str] = &[
    "embed",
    "w_embed",
    "tau",
    "q_fin",
    "w_final",
    "W_head",
    "ctl_fin",
    "ctl_msg",
    "ik_nvfp4_lut",
];
const KV_SUFFIXES: &[&str] = &["kcache", "vcache", "kring", "vring"];
const HIST_SUFFIXES: &[&str] = &["kraw", "vraw", "araw", "mraw"];

/// Splits `"L12_W_qx"` into `('L', Some(12), "W_qx")` and the generic `"A_ctl"` into
/// `('A', None, "ctl")`.
fn split_name(name: &str) -> Option<(char, Option<usize>, &str)> {
    let kind = name.chars().next().filter(|c| *c == 'L' || *c == 'A')?;
    let rest = &name[1..];
    let sep = rest.find('_')?;
    let idx = &rest[..sep];
    if idx.is_empty() {
        return Some((kind, None, &rest[sep + 1..]));
    }
    if idx.chars().all(|c| c.is_ascii_digit()) {
        return Some((kind, idx.parse().ok(), &rest[sep + 1..]));
    }
    None
}

fn is_weight_name(name: &str) -> bool {
    if GLOBAL_WEIGHTS.contains(&name) {
        return true;
    }
    match split_name(name) {
        Some(('L', _, _)) => true,
        Some(('A', _, what)) => what == "ctl" || what.ends_with("_cs") || what.ends_with("_sa"),
        _ => false,
    }
}

fn is_kv_name(name: &str) -> bool {
    matches!(split_name(name), Some(('A', _, what)) if KV_SUFFIXES.contains(&what))
}

fn is_hist_name(name: &str) -> bool {
    matches!(split_name(name), Some(('A', _, what)) if HIST_SUFFIXES.contains(&what))
}

/// Tensors of a prefill recipe that the driver binds to buffers of its own (not shared scratch).
fn is_prefill_special(name: &str) -> bool {
    matches!(
        name,
        "x_in" | "A_out" | "cursor" | SECOND_HALF | "ids" | "x0" | "h_final" | "h_in" | "ph"
    ) || (name.len() == 2
        && (name.starts_with('S') || name.starts_with('P'))
        && name.as_bytes()[1].is_ascii_digit())
}

/// Bytes of the prefill cursor tensor (`Int32 {1}`); the plan, the ledger and the arena size its
/// buffer from this one value.
const CURSOR_BYTES: u64 = 4;

/// The buffer the plan gives `n` bytes (`verified::ikh_buf_bytes`: at least one 256-byte unit,
/// rounded up to whole units). `IkPlan::try_build` counts every buffer of its plan through the
/// same verified function first, so recording that plan cannot overflow; any other size that
/// overflows here stops the load, as the ledger's own sums do.
fn align256(n: u64) -> u64 {
    crate::verified::ikh_buf_bytes(n).expect("buffer size checked by the Inkling 2 HBM plan")
}

/// Records every buffer of `m` (each sub-allocated 256-aligned, at least 256 bytes) under `cat`
/// of the verified five-category ledger: plan sums are ledger totals (law
/// `hbm_ledger_add_conserved`), never shell additions.
pub(crate) fn record_map(l: &mut HbmLedgerGuard, cat: HbmCat, m: &BTreeMap<String, u64>) {
    for &b in m.values() {
        l.record(cat, align256(b));
    }
}

/// The whole device-memory plan of one load in the verified five-category ledger: weights and
/// tables of the model, the tower and the drafter (`CatWeights`), global K / V caches and the
/// drafter's context (`CatKv`), the bounded rings and, with prefix reuse, their copy
/// (`CatCheckpoints`), activations (`CatScratch`), the shared recipe workspace (`CatOther`).
fn try_load_ledger(
    p: &IkPlan,
    ws: u64,
    vision: Option<&vision::IkvPlan>,
    drafter: Option<(&mtp::MtpPlan, &mtp::MtpGeom)>,
    ring_copy: bool,
) -> Result<HbmLedgerGuard, String> {
    // the load's total, part by part, refused by the verified core on u64 overflow before any
    // part is recorded in the (panicking) ledger
    use crate::verified::ikh_bytes_add;
    let over = || "Inkling 2 load HBM ledger total overflows u64".to_string();
    let base = p.ledger();
    let mut total = ikh_bytes_add(base.total_bytes(), ws).ok_or_else(over)?;
    // the tower's and the drafter's buffers come from their checkpoints, not from `IkPlan`: each
    // is checked here, so that recording them below cannot overflow (a refusal, not a panic)
    if let Some(v) = vision {
        let sizes = v.weights.values().chain(v.acts.values()).copied();
        let sizes = sizes.chain([v.xbuf_bytes, v.xbuf_bytes, v.feat_bytes]);
        total = ikh_bytes_add(total, checked_bytes(sizes)?).ok_or_else(over)?;
    }
    if let Some((mp, _)) = drafter {
        let sizes = mp.weights.values().chain(mp.state.values()).chain(mp.acts.values()).copied();
        total = ikh_bytes_add(total, checked_bytes(sizes)?).ok_or_else(over)?;
    }
    if ring_copy {
        total = ikh_bytes_add(total, p.ring_bytes()).ok_or_else(over)?;
        if let Some((mp, g)) = drafter {
            for (_, b) in mp.rings(g) {
                total = ikh_bytes_add(total, b).ok_or_else(over)?;
            }
        }
    }
    ikh_bytes_add(total, HBM_HEADROOM_BYTES).ok_or_else(over)?;

    let mut l = p.ledger();
    l.record(HbmCat::CatOther, ws);
    if let Some(v) = vision {
        v.record(&mut l);
    }
    if let Some((mp, _)) = drafter {
        mp.record(&mut l);
    }
    // reuse: the copy of the rings is as large as the rings
    if ring_copy {
        p.record_ring_copy(&mut l);
        if let Some((mp, g)) = drafter {
            mp.record_ring_copy(g, &mut l);
        }
    }
    Ok(l)
}

/// Itemised device-memory report for one Inkling 2 load (exact match to [`try_load_ledger`]).
#[allow(clippy::too_many_arguments)]
fn build_mem_report(
    p: &IkPlan,
    ws: u64,
    vision: Option<&vision::IkvPlan>,
    drafter: Option<(&mtp::MtpPlan, &mtp::MtpGeom)>,
    ring_copy: bool,
    model_name: &str,
    d: &IkDims,
    max_ctx: u64,
    prefill_tile: u64,
    step_rows: u64,
) -> crate::engine::mem_report::MemReport {
    build_mem_report_with_lanes(
        p,
        ws,
        vision,
        drafter,
        ring_copy,
        model_name,
        d,
        max_ctx,
        prefill_tile,
        step_rows,
        None,
    )
}

/// Itemised device-memory report for one Inkling 2 load with optional multi-lane plan.
#[allow(clippy::too_many_arguments)]
fn build_mem_report_with_lanes(
    p: &IkPlan,
    ws: u64,
    vision: Option<&vision::IkvPlan>,
    drafter: Option<(&mtp::MtpPlan, &mtp::MtpGeom)>,
    ring_copy: bool,
    model_name: &str,
    d: &IkDims,
    max_ctx: u64,
    prefill_tile: u64,
    step_rows: u64,
    lane_plan: Option<&lanes::IkLanePlan>,
) -> crate::engine::mem_report::MemReport {
    use crate::engine::mem_report::{
        inkling2_kv_part, inkling2_ring_part, inkling2_weight_part, MemReport,
    };
    let lanes_n = lane_plan.map_or(1, |lp| lp.lanes);
    let mut r = MemReport::new();
    r.add_classified_map(HbmCat::CatWeights, &p.weights, inkling2_weight_part);
    for lane in 0..lanes_n {
        r.add_classified_map(HbmCat::CatKv, &p.kv, inkling2_kv_part);
        r.add_classified_map(HbmCat::CatCheckpoints, &p.rings, inkling2_ring_part);
        if ring_copy {
            for (name, &bytes) in &p.rings {
                r.add(HbmCat::CatCheckpoints, "prefix", name, align256(bytes));
            }
            if let Some((mp, g)) = drafter {
                for (name, bytes) in mp.rings(g) {
                    r.add(HbmCat::CatCheckpoints, "prefix", &name, align256(bytes));
                }
            }
        }
        if let Some((mp, _)) = drafter {
            let kv_part = if lane == 0 {
                "kv-drafter"
            } else {
                "kv-drafter-lanes"
            };
            r.add_map(HbmCat::CatKv, &mp.state, |_| kv_part);
            if let Some(lp) = lane_plan {
                if lp.mt_c3_bytes > 0 {
                    let act_part = if lane == 0 {
                        "drafter"
                    } else {
                        "kv-drafter-lanes"
                    };
                    r.add(HbmCat::CatOther, act_part, "mt_c3", lp.mt_c3_bytes);
                }
            }
        }
        if let Some(lp) = lane_plan {
            for (name, bytes) in &lp.io_items {
                r.add(HbmCat::CatOther, "lanes", name, align256(*bytes));
            }
        }
    }
    r.add_map(HbmCat::CatScratch, &p.pf_scratch, |_| "prefill-scratch");
    let has_spec = drafter.is_some() || step_rows > 1;
    let step_part = if has_spec { "verify" } else { "activations" };
    r.add_map(HbmCat::CatOther, &p.step_acts, |n| {
        crate::engine::mem_report::tap_part(n).unwrap_or(step_part)
    });
    let pf_x = align256(p.pf_x_bytes);
    for _ in 0..p.pf_bufs {
        r.add(HbmCat::CatOther, "prefill", "prefill state buffer", pf_x);
    }
    for _ in 0..PF_DUMMIES {
        r.add(HbmCat::CatOther, "prefill", "prefill dummy buffer", pf_x);
    }
    r.add(HbmCat::CatOther, "prefill", "prefill final buffer", pf_x);
    r.add(HbmCat::CatOther, "prefill", "tile ids", align256(p.pf_ids_bytes));
    r.add(HbmCat::CatOther, "prefill", "tile cursor", align256(CURSOR_BYTES));
    if let Some(v) = vision {
        v.record_mem_report(&mut r);
    }
    if let Some((mp, g)) = drafter {
        r.add_map(HbmCat::CatWeights, &mp.weights, |_| "drafter");
        if let Some(lp) = lane_plan {
            r.add_map(HbmCat::CatOther, &lp.mtp_shared_acts, |_| "drafter");
            if lanes_n > 1 {
                r.set_source(
                    "kv-drafter-lanes",
                    format!("{} additional MTP drafter lane context states", lanes_n - 1),
                );
            }
        } else {
            r.add_map(HbmCat::CatOther, &mp.acts, |_| "drafter");
        }
        r.set_source(
            "drafter",
            format!(
                "MTP block drafter, {} layers, block {}",
                g.c.local.len(),
                g.c.block
            ),
        );
    }
    if let Some(lp) = lane_plan {
        r.add_map(HbmCat::CatOther, &lp.batched_shared_acts, |n| {
            crate::engine::mem_report::tap_part(n).unwrap_or("lanes")
        });
        r.set_source(
            "lanes",
            format!(
                "{lanes_n} parallel lanes: batched decode buffers & per-lane I/O at max_ctx={max_ctx}"
            ),
        );
    }
    if ring_copy {
        r.set_source(
            "prefix",
            format!("{lanes_n} lane(s): prefix reuse copy of sliding and convolution rings"),
        );
    }
    r.add(HbmCat::CatOther, "workspace", "shared recipe workspace", ws);
    if let Some(w) = &d.insight {
        r.set_source(
            "step-taps",
            format!(
                "NIC-core step taps: {} buffers of {} for the readers, the radar's summaries, the probes' weights",
                crate::engine::insight::tap_slots(),
                w.tensors.join(", ")
            ),
        );
    }
    r.set_source(
        "target",
        format!(
            "{model_name}, {} weights ({}), {} K/V",
            if d.fp8 { "FP8" } else { "BF16" },
            if d.routed { "routed MoE" } else { "dense MoE" },
            if d.kv_fp8 { "FP8" } else { "BF16" },
        ),
    );
    if lanes_n > 1 {
        r.set_source("kv-target", format!("{lanes_n} lane(s) global K/V caches"));
    }
    if !p.rings.is_empty() {
        r.set_source(
            "rings",
            format!(
                "{lanes_n} lane(s) sliding-window K/V rings ({} slots for window {})",
                d.ring, d.window
            ),
        );
    }
    r.set_source(
        "prefill-scratch",
        format!("prefill application scratch of a {prefill_tile}-row tile at {max_ctx} tokens"),
    );
    if has_spec {
        r.set_source(
            "verify",
            format!("verify rows ({step_rows} rows) of the speculative step at {max_ctx} tokens"),
        );
    } else {
        r.set_source(
            "activations",
            format!("single-row decode step and readout at {max_ctx} tokens"),
        );
    }
    r
}

fn gib(b: u64) -> f64 {
    b as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// What a speculative decode did after the first token.
#[derive(Debug, Default)]
struct SpecOutcome {
    launches: u64,
    drafted: u64,
    accepted: u64,
    decode_ms: f64,
    stopped_by_eos: bool,
    stopped_by_cancel: bool,
}

/// Unused state and message slots of a prefill recipe are bound to buffers of their own (a
/// launch refuses one address under two tensors).
const PF_DUMMIES: usize = 8;

/// Exact device-memory plan of one configuration, computed from the graphs before any allocation.
#[derive(Debug, Clone, Default)]
struct IkPlan {
    weights: BTreeMap<String, u64>,
    /// Global layers' K / V caches (grow with the context).
    kv: BTreeMap<String, u64>,
    /// Sliding layers' K / V rings and the convolutions' history rings (bounded).
    rings: BTreeMap<String, u64>,
    step_acts: BTreeMap<String, u64>,
    pf_scratch: BTreeMap<String, u64>,
    /// Bytes of one prefill row buffer `{hid, tile}`, and how many hold layer outputs.
    pf_x_bytes: u64,
    pf_bufs: usize,
    pf_ids_bytes: u64,
    /// The step taps' buffers among `step_acts` that a NIC core reads, with their bytes
    /// (`insight::plan`; empty without taps).
    tap_lens: crate::engine::insight::CoreRead,
}

/// Bytes of a dense tensor of `elem_bytes`-byte elements: its extent one dimension at a time
/// (`verified::ikh_stack`, `None` on u64 overflow). Its buffer is counted by `IkPlan::try_build`.
fn checked_tensor_bytes(name: &str, elem_bytes: u64, dims: &[u64]) -> Result<u64, String> {
    dims.iter()
        .try_fold(elem_bytes, |acc, &dim| crate::verified::ikh_stack(acc, dim))
        .ok_or_else(|| format!("tensor '{name}' byte size overflows u64: {dims:?}"))
}

/// The buffer the plan gives `n` bytes (`verified::ikh_buf_bytes`), refused on u64 overflow.
fn checked_align256(n: u64) -> Result<u64, String> {
    crate::verified::ikh_buf_bytes(n)
        .ok_or_else(|| format!("buffer size {n} aligned to 256 overflows u64"))
}

/// The next prefill tile the fit search tries after `tile` did not fit: half of it, never below
/// one row; `None` once `tile` is the smallest it tries (#157).
// TODO(rusty-bends-overhaul): Some(n) => 1 <= n < tile; None iff tile <= IK_MIN_PREFILL_TILE.
fn ik_prefill_tile_next(tile: u64) -> Option<u64> {
    (tile > IK_MIN_PREFILL_TILE).then(|| (tile / 2).max(1))
}

/// Every token the head can emit must have an embedding row: an emitted (or forced) token is fed
/// back to the gather of `vocab_in` rows, so a model whose output vocabulary is wider is refused
/// at load (#157).
// TODO(rusty-bends-overhaul): Ok iff 0 < vocab_out <= vocab_in.
fn ik_vocab_ok(vocab_in: u64, vocab_out: u64) -> Result<(), String> {
    if vocab_out == 0 || vocab_out > vocab_in {
        return Err(format!(
            "Inkling 2: the output vocabulary ({vocab_out}) must be non-empty and no wider than the embedding rows ({vocab_in})"
        ));
    }
    Ok(())
}

/// The plan's bytes of the buffers `sizes` (each as [`checked_align256`] gives it), refused on
/// u64 overflow: the fallible form of [`record_map`]'s total.
// TODO(rusty-bends-overhaul): Ok(t) => t == sum of ikh_buf_bytes(b); Err iff a buffer or the sum overflows.
fn checked_bytes(sizes: impl IntoIterator<Item = u64>) -> Result<u64, String> {
    sizes.into_iter().try_fold(0u64, |acc, b| {
        crate::verified::ikh_bytes_add(acc, checked_align256(b)?)
            .ok_or_else(|| "Inkling 2 load HBM ledger total overflows u64".to_string())
    })
}

impl IkPlan {
    /// Fallible device-memory plan builder (`try_*` propagates verified extent / graph errors).
    fn try_build(
        d: &IkDims,
        max_ctx: u64,
        max_chunks: u64,
        tile: u64,
        step_rows: u64,
    ) -> Result<Self, String> {
        let mut p = Self::default();
        let mut widths = vec![1u64];
        if step_rows > 1 {
            widths.push(step_rows);
        }
        for t in widths {
            let step = try_build_step_graph(d, max_ctx, max_chunks, t, &[])?;
            for (name, dt, dims, _bytes) in step.persistent_tensor_specs() {
                let bytes = checked_tensor_bytes(&name, dt.byte_size(), &dims)?;
                let (map, size) = if is_weight_name(&name) {
                    let verified_bytes = if d.routed {
                        match split_name(&name) {
                            Some((
                                'L',
                                Some(layer),
                                what @ ("W13_c" | "W13_s" | "W2_c" | "W2_s"),
                            )) => {
                                let fmt = d
                                    .layer_fmt
                                    .get(layer)
                                    .copied()
                                    .unwrap_or(packer::IkExpertFmt::W8);
                                let (ext, want_scale) = if what.starts_with("W13") {
                                    (
                                        packer::routed_layer_extents(
                                            fmt,
                                            d.hid,
                                            crate::verified::ikr_gu_tiles(d.ef),
                                            d.ne,
                                        )?,
                                        what == "W13_s",
                                    )
                                } else {
                                    (
                                        packer::routed_layer_extents(
                                            fmt,
                                            d.ef,
                                            crate::verified::ikr_dn_tiles(d.hid),
                                            d.ne,
                                        )?,
                                        what == "W2_s",
                                    )
                                };
                                let vb = if want_scale {
                                    ext.scale_bytes
                                } else {
                                    ext.code_bytes
                                };
                                if vb != bytes {
                                    return Err(format!(
                                        "routed weight '{name}' graph bytes {bytes} disagree with verified extent {vb}"
                                    ));
                                }
                                vb
                            }
                            _ => bytes,
                        }
                    } else {
                        bytes
                    };
                    (&mut p.weights, verified_bytes)
                } else if is_kv_name(&name) {
                    (
                        if name.ends_with("ring") {
                            &mut p.rings
                        } else {
                            &mut p.kv
                        },
                        bytes,
                    )
                } else if is_hist_name(&name) {
                    (&mut p.rings, bytes)
                } else {
                    (&mut p.step_acts, bytes)
                };
                let e = map.entry(name).or_insert(0);
                *e = (*e).max(size);
            }
        }
        let mut graphs = vec![
            build_embed_graph(d, tile, &[]),
            build_final_graph(d, tile, &[]),
            build_head_graph(d, &[]),
        ];
        for t in ik_plan_app_widths(d.routed, tile) {
            for kind in d.kinds() {
                graphs.push(try_build_app_graph(d, kind, t, max_ctx, max_chunks, &[])?);
            }
        }
        for gb in &graphs {
            for (name, dt, dims, _bytes) in gb.persistent_tensor_specs() {
                if is_prefill_special(&name)
                    || is_weight_name(&name)
                    || is_kv_name(&name)
                    || is_hist_name(&name)
                {
                    continue;
                }
                let bytes = checked_tensor_bytes(&name, dt.byte_size(), &dims)?;
                let e = p.pf_scratch.entry(name).or_insert(0);
                *e = (*e).max(bytes);
            }
        }
        let (_, n) = source_buffers_keep(&d.wires[..d.n_apps], d.fin_states(), &d.keep_srcs);
        p.pf_bufs = n;
        // a prefill row buffer is BF16 `{hid, tile}`, the prefill ids are i32 `{tile}`
        p.pf_x_bytes = checked_tensor_bytes("x", 2, &[d.hid, tile])?;
        p.pf_ids_bytes = checked_tensor_bytes("ids", 4, &[tile])?;
        if crate::verified::ikr_sampler_vocab_ok(d.vocab_out, d.vocab_pad) {
            for (name, bytes) in crate::engine::sampler::sampler_param_specs() {
                p.step_acts.insert(name.to_string(), bytes);
            }
        }
        // the enqueue-ahead step's second cursor (its first step reads `cursor`)
        p.step_acts.insert("cursor_b".to_string(), CURSOR_BYTES);
        // step taps: the slot buffers of every tapped tensor, the radar's summaries and the
        // probes' weights (the one-row and the verify step share their buffers by name)
        if let Some(w) = &d.insight {
            p.tap_lens = crate::engine::insight::plan(w, &insight_rt::tap_model(d), &mut p.step_acts, true)?;
        }
        // Every buffer `record` puts in the ledger (and the rings once more, for the copy prefix
        // reuse keeps), counted as the plan allocates it: the verified core refuses a plan whose
        // total overflows u64, so recording it later cannot.
        let over = || "Inkling 2 HBM plan total overflows u64".to_string();
        let mut total = 0u64;
        let pf_rows = std::iter::repeat_n(&p.pf_x_bytes, p.pf_bufs + PF_DUMMIES + 1);
        let cursor = CURSOR_BYTES;
        for &b in p
            .weights
            .values()
            .chain(p.kv.values())
            .chain(p.rings.values())
            .chain(p.rings.values())
            .chain(p.step_acts.values())
            .chain(p.pf_scratch.values())
            .chain(pf_rows)
            .chain([&p.pf_ids_bytes, &cursor])
        {
            total = crate::verified::ikh_plan_add(total, b).ok_or_else(over)?;
        }
        Ok(p)
    }

    /// `step_rows`: the widest decode-step pass (1: the one-row step only).
    #[cfg(test)]
    fn build(d: &IkDims, max_ctx: u64, max_chunks: u64, tile: u64, step_rows: u64) -> Self {
        Self::try_build(d, max_ctx, max_chunks, tile, step_rows).expect("valid Inkling 2 HBM plan")
    }

    fn sum(m: &BTreeMap<String, u64>) -> u64 {
        let mut l = HbmLedgerGuard::new();
        record_map(&mut l, HbmCat::CatOther, m);
        l.total_bytes()
    }

    /// Records every buffer of the plan in the verified ledger: weights and tables
    /// (`CatWeights`), global K / V caches (`CatKv`), the bounded rings (`CatCheckpoints`),
    /// activations (`CatScratch`: the step's, the prefill scratch, the prefill row buffers one by
    /// one, the prefill ids and the cursor).
    fn record(&self, l: &mut HbmLedgerGuard) {
        record_map(l, HbmCat::CatWeights, &self.weights);
        record_map(l, HbmCat::CatKv, &self.kv);
        record_map(l, HbmCat::CatCheckpoints, &self.rings);
        record_map(l, HbmCat::CatScratch, &self.step_acts);
        record_map(l, HbmCat::CatScratch, &self.pf_scratch);
        for _ in 0..self.pf_bufs + PF_DUMMIES + 1 {
            l.record(HbmCat::CatScratch, align256(self.pf_x_bytes));
        }
        l.record(HbmCat::CatScratch, align256(self.pf_ids_bytes));
        l.record(HbmCat::CatScratch, align256(CURSOR_BYTES));
    }

    /// The copy of the bounded rings prefix reuse keeps (`CatCheckpoints`).
    fn record_ring_copy(&self, l: &mut HbmLedgerGuard) {
        record_map(l, HbmCat::CatCheckpoints, &self.rings);
    }

    fn ledger(&self) -> HbmLedgerGuard {
        let mut l = HbmLedgerGuard::new();
        self.record(&mut l);
        l
    }

    fn weights_bytes(&self) -> u64 {
        self.ledger().breakdown().0
    }

    fn kv_bytes(&self) -> u64 {
        self.ledger().breakdown().1
    }

    fn ring_bytes(&self) -> u64 {
        self.ledger().breakdown().2
    }

    fn act_bytes(&self) -> u64 {
        self.ledger().breakdown().3
    }
}

/// Host-only device-memory plan of an Inkling 2 configuration, in bytes:
/// `[weights + tables, global K/V caches, rings, activations]` (the shared recipe workspace comes
/// on top), for the dense expert form and its prefill tile: what `Inkling2Engine::load` allocates
/// for the same inputs when it runs the experts dense (the routed form, which `--moe-form`
/// decides at load, plans another tile and expert layout).
pub fn hbm_plan_bytes(spec: &ModelSpec, max_ctx: u64, prefill_tile: u64) -> Result<[u64; 4], String> {
    let max_ctx = align_up(max_ctx.max(IK_CHUNK), IK_CHUNK);
    let tile = crate::verified::ikr_prefill_tile(
        prefill_tile,
        false,
        IK_ROUTED_MAX_PREFILL_TILE,
        IK_MAX_PREFILL_TILE,
    );
    let d = IkDims::from_spec(spec, tile)?;
    let p = IkPlan::try_build(&d, max_ctx, max_ctx / IK_CHUNK, tile, 1)?;
    let (w, kv, rings, acts, _) = p.ledger().breakdown();
    Ok([w, kv, rings, acts])
}

/// Host-only itemised device-memory report and verified plan total of an Inkling 2 configuration.
pub fn hbm_plan_report(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    let max_ctx = align_up(max_ctx.max(IK_CHUNK), IK_CHUNK);
    let tile = crate::verified::ikr_prefill_tile(
        prefill_tile,
        false,
        IK_ROUTED_MAX_PREFILL_TILE,
        IK_MAX_PREFILL_TILE,
    );
    let d = IkDims::from_spec(spec, tile)?;
    let p = IkPlan::try_build(&d, max_ctx, max_ctx / IK_CHUNK, tile, 1)?;
    let ws = MIN_SHARED_WORKSPACE_BYTES;
    let total = try_load_ledger(&p, ws, None, None, false)?.total_bytes();
    let report = build_mem_report(&p, ws, None, None, false, "inkling2", &d, max_ctx, tile, 1);
    Ok((report, total))
}

/// Reads the context limit (`model_max_length` or `max_position_embeddings` of the text config)
/// and the generation config's extra end-of-sequence ids.
fn read_model_limits(cfg: &EngineConfig) -> (u64, Vec<i32>) {
    let mut max_pos = 0u64;
    if let Ok(txt) = std::fs::read_to_string(cfg.model_dir.join("config.json")) {
        if let Ok(root) = parse_json(&txt) {
            let tc = root.get("text_config").unwrap_or(&root);
            for key in ["max_position_embeddings", "model_max_length"] {
                if let Some(v) = tc.get(key).and_then(JsonValue::as_u64) {
                    max_pos = max_pos.max(v);
                }
            }
        }
    }
    let mut eos = Vec::new();
    for file in ["generation_config.json", "config.json"] {
        if let Ok(txt) = std::fs::read_to_string(cfg.model_dir.join(file)) {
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
    }
    eos.sort_unstable();
    eos.dedup();
    (max_pos, eos)
}

// ============================================================================
// Live Gaudi 2 Inkling 2 engine
// ============================================================================

/// The prompt tiles of a prefill of the rows `start..len` (the tiles [`ik_tile_at`] picks: full
/// tiles, then a padded tail, or a tail split into smaller ladder tiles at the context's end).
// TODO(rusty-bends-overhaul): the count equals the tiles of the `ik_tile_at` walk from `start`
// to `len`, and is zero exactly when start >= len.
pub(super) fn ik_prefill_tiles(start: u64, len: u64, tile: u64, max_ctx: u64, max_chunks: u64) -> u64 {
    if tile == 0 {
        return 0;
    }
    crate::engine::prefill_shapes::walk(start, len, &|pos, left| {
        (ik_tile_at(pos, left, tile, max_ctx, max_chunks).0, ())
    })
    .len() as u64
}

/// A prompt's prefill between two tiles (lanes run it slice by slice): the rows done, the tiles
/// left, and what the readout after the last tile needs.
pub(super) struct IkPrefill {
    pos: usize,
    tiles_left: u64,
    last_tile: u64,
    last_valid: u64,
    recipe_ms: f64,
    /// The last tile ran, and with it the final mix the readout reads.
    head_due: bool,
    /// The first tile ran (and the vision tower before it).
    begun: bool,
    /// Launches of the tile loop so far (the windows of `--profile-steps pA-B` count them).
    launches: u64,
}

impl IkPrefill {
    /// Tiles not run yet.
    pub(super) fn tiles_left(&self) -> u64 {
        self.tiles_left
    }

    /// First-use recipe compile time inside the tiles and readout run so far, in ms.
    pub(super) fn recipe_ms(&self) -> f64 {
        self.recipe_ms
    }
}

/// Live Intel Gaudi 2 execution engine for Inkling 2 decoders (BF16 weights, `K = 0`).
///
/// Field declaration order ensures all `CompiledRecipe`s and `PinnedBuf`s are dropped
/// **before** `dev: HpuDevice` (which drains all streams and releases the device).
pub struct Inkling2Engine {
    spec: ModelSpec,
    dims: IkDims,
    max_ctx: u64,
    max_chunks: u64,
    prefill_tile: u64,
    eos_ids: Vec<i32>,
    verbose: bool,
    driver_version: String,
    cache: RecipeCache,
    elf_hashes: Vec<(String, String)>,
    samp_ready: bool,
    samp_elf_hashes: Vec<(String, String)>,
    /// Debug: prefill the prompt one row at a time with the decode step.
    step_prefill: bool,
    /// Debug: directory the step's tensors are written to after the prompt.
    dump_dir: Option<std::path::PathBuf>,
    /// Debug: rows of the passes a greedy request is run again with (0: off).
    verify_check: u64,
    /// Speculative decoding: the drafter and the rows of a verify pass (the last token and its
    /// drafts); `None`: every request is `K = 0`.
    draft: Option<SpecConfig>,
    spec_rows: u64,
    /// Requests served so far (the host oracle drafter's streams are per request).
    requests: usize,
    // reuse: the rows the card holds for the next request, and the copy of the rings
    reuse: reuse::IkReuse,

    // Recipes (must drop before `dev`)
    head: CompiledRecipe,
    head_samp: Option<CompiledRecipe>,
    step_recipes: BTreeMap<(u64, u64), (CompiledRecipe, PreparedLaunch)>, // (rows, bucket)
    step_samp_recipes: BTreeMap<(u64, u64), (CompiledRecipe, PreparedLaunch)>, // (rows, bucket)
    /// Enqueue-ahead bindings of the one-row step per bucket: parity 1 reads the token
    /// parity 0 wrote (and the second cursor), so a step can be queued before its
    /// predecessor's token is read back.
    step_fb: BTreeMap<(u64, u64), [PreparedLaunch; 2]>,
    step_samp_fb: BTreeMap<(u64, u64), [PreparedLaunch; 2]>,
    /// The engine's enqueue-ahead switch (`--k0-pipeline`), from load.
    step_k0_pipeline: bool,
    /// `--sample-check`: on-card sampled rows the host re-sampled this request, and how many
    /// of those picked another token.
    samp_check_rows: u64,
    samp_check_bad: u64,
    /// Tokens a sampled request produces before a step is queued behind another (`--k0-hold`).
    step_k0_hold: u64,
    embed_recipes: HashMap<u64, CompiledRecipe>,                   // T
    final_recipes: HashMap<u64, CompiledRecipe>,                   // T
    app_recipes: HashMap<(IkKind, u64, u64), CompiledRecipe>,      // (kind, T, chunks; 0 sliding)
    /// Per application: the pre-validated prefill launch of its current `(T, chunks)`.
    pf_prepared: Vec<Option<(u64, u64, PreparedLaunch)>>,
    /// The block drafter of `mtp.safetensors` (its recipes; must drop before `dev`).
    mtp: Option<mtp::MtpState>,
    /// FP8 activation-scale calibrator (`--fp8-calibrate`, BF16 graphs only).
    cal: Option<crate::engine::fp8_graph::ActCalibrator>,
    /// Multi-lane batched decode runtime (`None` when `--parallel 1`).
    lanes: Option<lanes::IkLaneRt>,
    /// The step taps (`--context-radar`, `--mind-reader`, `--circuit-breaker-nic`,
    /// `--tap-capture`; `None`: all off). Its readers stop before `dev` drops.
    insight: Option<insight_rt::IkTaps>,
    /// `--circuit-breaker`: the watcher of the single stream's request now running.
    breaker: Option<Arc<crate::circuit_breaker::Breaker>>,

    // Reusable pinned host staging buffer (must drop before `dev`)
    stage_io: PinnedBuf,
    // vision: the image tower and its request state (recipes and pinned memory: before `dev`)
    vision: Option<vision::IkVision>,

    // HBM address maps (sub-allocated from sealed arenas owned by `dev`)
    weights_addr: BTreeMap<String, u64>,
    kv_addr: BTreeMap<String, (u64, u64)>,
    step_act_addr: BTreeMap<String, (u64, u64)>,
    pf_scratch: BTreeMap<String, u64>,
    /// Row buffers of a prefill tile: the layer outputs' buffers, then the dummies.
    pf_buf: Vec<u64>,
    pf_dummy: Vec<u64>,
    /// The buffer of each source of the wiring.
    buf_of_src: Vec<usize>,
    pf_ids: u64,
    pf_cursor: u64,
    pf_hfin: u64,
    hbm_bytes: [u64; 5],
    live: Arc<LiveReporter>,
    /// Device-trace windows of the prefill launches (`--profile-steps pA-B`).
    prof: Option<crate::engine::prof_rt::ProfRt>,

    // Device handle (dropped LAST)
    dev: HpuDevice,
}

impl Drop for Inkling2Engine {
    fn drop(&mut self) {
        let sync_ok = self.dev.sync_all().is_ok();
        if !sync_ok
            || self.dev.is_undrained()
            || self.lanes.as_ref().is_some_and(|rt| rt.drain_failed)
        {
            if !sync_ok {
                self.dev.mark_undrained();
            }
            eprintln!(
                "[gaudium] warning: Inkling2Engine dropping with unconfirmed stream drain; preserving recipes, HBM allocations, and pinned host buffers until device teardown"
            );
            self.preserve_resources_for_teardown();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn select_tile_for_ws(
    spec: &ModelSpec,
    routed: bool,
    layer_fmt: &[packer::IkExpertFmt],
    use_fp8: bool,
    kv_fp8: bool,
    apps_cut: Option<usize>,
    mtp_cfg: &Option<mtp::MtpConfig>,
    mtp_layers_fp8: bool,
    mtp_head_fp8: bool,
    vision: Option<&vision::IkVision>,
    max_ctx: u64,
    max_chunks: u64,
    step_rows: u64,
    samp_ready: bool,
    lanes_n: usize,
    init_tile: u64,
    mut snap_on: bool,
    assumed_ws: u64,
    free_hbm: u64,
    has_dev: bool,
    check_single_fit: &dyn Fn(u64) -> Result<(), String>,
    verbose: bool,
    insight: Option<&crate::engine::insight::Want>,
) -> Result<
    (
        u64,
        IkDims,
        IkPlan,
        Option<(mtp::MtpGeom, [mtp::MtpTap; 4])>,
        Option<mtp::MtpPlan>,
        Option<lanes::IkLanePlan>,
        bool,
    ),
    String,
> {
    let mut tile = init_tile;
    let layer_fmt_vec = layer_fmt.to_vec();
    loop {
        // rings hold their window beside the widest pass (a prefill tile or a multi-row step)
        let mut d = IkDims::from_spec(spec, tile.max(step_rows))?
            .with_routed(routed, layer_fmt_vec.clone())
            .with_fp8(use_fp8)
            .with_kv_fp8(kv_fp8, max_ctx)?;
        if let Some(n) = apps_cut {
            d.n_apps = n.clamp(1, d.apps.len());
        }
        d.insight = insight.cloned();
        // the drafter: its taps stay in the prefill tile's buffers, its state is planned here
        let mtp_geo = match mtp_cfg {
            Some(c) => {
                let taps = c.check_target(&d)?;
                d.keep_srcs = taps
                    .iter()
                    .filter_map(|t| match t {
                        mtp::MtpTap::Source(s) => Some(*s),
                        mtp::MtpTap::Final => None,
                    })
                    .collect();
                Some((
                    mtp::MtpGeom::new(c.clone(), &d, max_ctx, tile.max(step_rows))?
                        .with_fp8(mtp_layers_fp8, mtp_head_fp8),
                    taps,
                ))
            }
            None => None,
        };
        let p = IkPlan::try_build(&d, max_ctx, max_chunks, tile, step_rows)?;
        let mp = mtp_geo.as_ref().map(|(g, _)| mtp::MtpPlan::build(g));
        let mtp_bytes = mp.as_ref().map_or(0, mtp::MtpPlan::total);
        let lp_opt = if lanes_n > 1 {
            Some(lanes::IkLanePlan::try_build(
                &d,
                &p,
                max_ctx,
                max_chunks,
                assumed_ws,
                vision,
                mp.as_ref().zip(mtp_geo.as_ref().map(|(g, _)| g)),
                samp_ready,
                step_rows,
                lanes_n,
                snap_on,
            )?)
        } else {
            None
        };
        let total = match &lp_opt {
            Some(lp) => lp.total_bytes()?,
            None => try_load_ledger(
                &p,
                assumed_ws,
                vision.map(vision::IkVision::memory_plan),
                mp.as_ref().zip(mtp_geo.as_ref().map(|(g, _)| g)),
                snap_on,
            )?
            .total_bytes(),
        };
        let fit_res = if has_dev {
            match &lp_opt {
                Some(lp) => lp
                    .check_fit(free_hbm.saturating_sub(HBM_HEADROOM_BYTES), max_ctx)
                    .map(|_| ()),
                None => check_single_fit(total),
            }
        } else {
            Ok(())
        };
        let next_tile = ik_prefill_tile_next(tile);
        match fit_res {
            Ok(()) => return Ok((tile, d, p, mtp_geo, mp, lp_opt, snap_on)),
            Err(e) if next_tile.is_none() => {
                if lanes_n > 1 && snap_on {
                    snap_on = false;
                    tile = init_tile;
                    if verbose {
                        eprintln!(
                            "[gaudium] inkling2: parallel={lanes_n} disables prefix snapshot ring copy to fit HBM (live prefix reuse remains active)"
                        );
                    }
                    continue;
                }
                if lp_opt.is_some() {
                    return Err(e);
                }
                return Err(format!(
                    "HBM plan does not fit at max_ctx={max_ctx} even with a {tile}-row prefill tile: planned {:.2} GiB (weights {:.2}, global KV {:.2}, rings {:.2}, activations {:.2}, drafter {:.2}, workspace {:.2}) of {:.2} GiB free: {e}",
                    gib(total),
                    gib(p.weights_bytes()),
                    gib(p.kv_bytes()),
                    gib(p.ring_bytes()),
                    gib(p.act_bytes()),
                    gib(mtp_bytes),
                    gib(assumed_ws),
                    gib(free_hbm),
                ));
            }
            Err(_) => {
                if verbose {
                    eprintln!(
                        "[gaudium] inkling2: plan with a {tile}-row prefill tile needs {:.2} GiB (activations {:.2} GiB); trying {}",
                        gib(total),
                        gib(p.act_bytes()),
                        next_tile.unwrap_or(tile)
                    );
                }
                if let Some(n) = next_tile {
                    tile = n;
                }
            }
        }
    }
}

fn finalize_multilane_plan(
    dims: &IkDims,
    plan: &IkPlan,
    max_ctx: u64,
    max_chunks: u64,
    ws_bytes: u64,
    vision: Option<&vision::IkVision>,
    mtp: Option<(&mtp::MtpPlan, &mtp::MtpGeom)>,
    samp_ready: bool,
    step_rows: u64,
    lanes_n: usize,
    init_snap_on: bool,
    usable_opt: Option<u64>,
) -> Result<(lanes::IkLanePlan, bool), String> {
    let lp = lanes::IkLanePlan::try_build(
        dims,
        plan,
        max_ctx,
        max_chunks,
        ws_bytes,
        vision,
        mtp,
        samp_ready,
        step_rows,
        lanes_n,
        init_snap_on,
    )?;
    let Some(usable) = usable_opt else {
        return Ok((lp, init_snap_on));
    };
    if let Err(err) = lp.check_fit(usable, max_ctx) {
        if init_snap_on {
            let lp_nosnap = lanes::IkLanePlan::try_build(
                dims, plan, max_ctx, max_chunks, ws_bytes, vision, mtp, samp_ready, step_rows,
                lanes_n, false,
            )?;
            lp_nosnap.check_fit(usable, max_ctx)?;
            eprintln!(
                "[gaudium] inkling2 lanes: ws {:.2} MiB leaves no room for per-lane snapshot rings at {max_ctx} ctx ({err}), disabling prefix snapshot",
                mib(ws_bytes)
            );
            return Ok((lp_nosnap, false));
        }
        return Err(err);
    }
    Ok((lp, init_snap_on))
}

// SAFETY: `Inkling2Engine` exclusively owns its SynapseAI device context, streams, compiled
// recipes, pinned host buffers and launch descriptors; no handle is accessed concurrently, so
// moving ownership across threads (behind a `Mutex` in the server) is safe.
unsafe impl Send for Inkling2Engine {}

impl Inkling2Engine {
    /// Opens the card, validates the model, plans and seals device memory, uploads the weights.
    pub fn load(cfg: &EngineConfig) -> Result<Self, String> {
        Self::load_or_plan(cfg, None).map(|o| o.expect("live Inkling 2 engine"))
    }

    /// Compiles every load-time, prefill, decode, drafter, vision, and batched-lane recipe for
    /// `cfg` and `requests` into the recipe cache without opening a Gaudi 2 device.
    pub fn build_cache(
        cfg: &EngineConfig,
        requests: &[crate::engine::BuildRequest<'_>],
    ) -> Result<(), String> {
        Self::load_or_plan(cfg, Some(requests)).map(|_| ())
    }

    fn load_or_plan(
        cfg: &EngineConfig,
        build_requests: Option<&[crate::engine::BuildRequest<'_>]>,
    ) -> Result<Option<Self>, String> {
        let plan_only = build_requests.is_some();
        let t_start = Instant::now();
        let model_name = cfg
            .model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("gaudium-model")
            .to_string();

        // A GGUF file (or a directory of its shards) carries the geometry in its metadata.
        let gguf = if crate::gguf::looks_like_gguf(&cfg.model_dir) {
            Some(Arc::new(
                crate::gguf::Gguf::open(&cfg.model_dir).map_err(|e| format!("open GGUF: {e}"))?,
            ))
        } else {
            None
        };
        let mut spec = match &gguf {
            Some(g) => ModelSpec::from_config_json(&gguf_source::config_json(g)?)
                .map_err(|e| format!("GGUF metadata: {e}"))?,
            None => ModelSpec::from_config_file(cfg.model_dir.join("config.json"))
                .map_err(|e| format!("load config.json: {e}"))?,
        };
        if spec.family != ModelFamily::Inkling2 {
            return Err("Inkling2Engine: the model is not an Inkling 2 model".into());
        }
        spec.validate()
            .map_err(|e| format!("verified ModelSpec validation failed: {e}"))?;
        let routed_ok = inkling2_routed_ok(&spec);
        let routed = match crate::verified::ikr_decide_moe(true, cfg.moe_form, routed_ok) {
            crate::verified::IkMoeDecision::IkDecRouted => true,
            crate::verified::IkMoeDecision::IkDecDense => false,
            crate::verified::IkMoeDecision::IkDecRefused => {
                return Err(format!(
                    "Inkling 2 routed MoE requires hidden % 256 == 0, moe_intermediate % 128 == 0, \
                     experts in 128..={IK_RO_MAX_NE} (multiple of 128), top_k in 1..={IK_RO_MAX_K}, \
                     got hidden={} ef={} ne={} ek={}",
                    spec.hidden, spec.moe_intermediate, spec.n_experts, spec.experts_per_tok
                ));
            }
        };
        spec.moe_routed = routed;
        // (this engine builds no FP8 readout: a request for one is refused here, not ignored)
        crate::engine::lm_head::resolve(cfg.lm_head, &mut spec, cfg.verbose)?;
        let store;
        let st_source;
        let gg_source;
        let source: &dyn packer::IkSource = match &gguf {
            Some(g) => {
                gg_source = gguf_source::GgufSource::new(Arc::clone(g))?;
                &gg_source
            }
            None => {
                store = crate::safetensors::SafetensorsStore::open(&cfg.model_dir)
                    .map_err(|e| format!("open safetensors: {e}"))?;
                st_source = packer::StSource::new(&store)
                    .with_amax_bf16(std::env::var("GAUDIUM_IK_AMAX_BF16").is_ok_and(|v| v == "1"));
                &st_source
            }
        };
        let layer_fmt: Vec<packer::IkExpertFmt> = if routed {
            (0..spec.n_layers as usize)
                .map(|l| source.expert_fmt(l))
                .collect::<Result<_, _>>()?
        } else {
            Vec::new()
        };
        crate::core::kv_cache::check_engine_setting_taken(true, false, cfg.kv_dtype, "Inkling 2")?;
        let kv_fp8 = crate::verified::kv_is_fp8(cfg.kv_dtype);
        if cfg.kv_calibrate {
            return Err(
                "Inkling 2 computes FP8 KV multipliers analytically from model metadata and needs no --kv-calibrate pass"
                    .into(),
            );
        }
        let act_path = crate::engine::fp8_pack::act_path_of(cfg);
        let has_trunk_table = act_path.is_file();
        let use_fp8 = match crate::verified::ikf_decide_weights(
            fp8::trunk_prec_req(cfg.precision)?,
            cfg.fp8_calibrate,
            has_trunk_table,
        ) {
            crate::verified::IkFp8Decision::IkRunBf16 => false,
            crate::verified::IkFp8Decision::IkRunFp8 => true,
            crate::verified::IkFp8Decision::IkRefuseNoTable => {
                return Err(format!(
                    "Inkling 2 --precision fp8 requires an activation-scale table at {}; calibrate with `gaudium --fp8-calibrate --model {} ...` or pass `--fp8-act <file>`",
                    act_path.display(),
                    cfg.model_dir.display()
                ));
            }
        };
        let trunk_act = if use_fp8 {
            crate::fp8::load_act_scales(&act_path)
                .map_err(|e| format!("Inkling 2 FP8 table {}: {e}", act_path.display()))?
        } else {
            BTreeMap::new()
        };
        // Speculative decoding: the rows of a verify pass are the last token and its drafts.
        let spec_cfg = cfg.spec.clone();
        // the checkpoint's own block drafter (`--spec mtp`, `--draft-model <id>=mtp`)
        let mtp_cfg = match spec_cfg.as_ref().map(|s| &s.method) {
            Some(SpecMethod::Mtp { tree: None, .. }) => {
                // [drafter of a GGUF model] its own drafter file beside the model (`mtp::gguf`)
                if let Some(g) = &gguf {
                    Some(mtp::gguf::model_drafter(&cfg.model_dir, g)?)
                } else {
                    let txt = std::fs::read_to_string(cfg.model_dir.join("config.json"))
                        .map_err(|e| format!("read config.json: {e}"))?;
                    Some(mtp::MtpConfig::from_config_json(&txt)?)
                }
            }
            _ => None,
        };
        let cal_mtp = cfg.step.draft_fp8_calibrate.is_some();
        let mtp_table_path = mtp::mtp_act_table_path(&cfg.model_dir, &cfg.step);
        let has_mtp_table = mtp_table_path.is_file();
        let mtp_layers_fp8 = if mtp_cfg.is_some() {
            match crate::verified::ikf_decide_mtp_layers(
                cfg.step.draft_fp8.is_some(),
                cfg.step.draft_fp8.unwrap_or(false),
                cal_mtp,
                has_mtp_table,
            ) {
                crate::verified::IkFp8Decision::IkRunBf16 => false,
                crate::verified::IkFp8Decision::IkRunFp8 => true,
                crate::verified::IkFp8Decision::IkRefuseNoTable => {
                    return Err(format!(
                        "Inkling 2 --draft-fp8 requires an activation-scale table at {}; calibrate with `--draft-fp8-calibrate {}` or pass `--draft-fp8-act <file>`",
                        mtp_table_path.display(),
                        mtp_table_path.display()
                    ));
                }
            }
        } else {
            false
        };
        let mtp_head_fp8 = if mtp_cfg.is_some() {
            match crate::verified::ikf_decide_mtp_head(
                mtp_layers_fp8,
                cal_mtp,
                mtp::mtp_head_prec_req(cfg.step.draft_head_fp8),
            ) {
                crate::verified::IkHeadDecision::IkHeadBf16 => false,
                crate::verified::IkHeadDecision::IkHeadFp8 => true,
                crate::verified::IkHeadDecision::IkHeadRefuseNoLayers => {
                    return Err(
                        "Inkling 2 --draft-head fp8 requires FP8 drafter layers (--draft-fp8 or a calibrated drafter table)"
                            .into(),
                    );
                }
            }
        } else {
            false
        };
        let mtp_act = if mtp_layers_fp8 {
            crate::fp8::load_act_scales(&mtp_table_path)
                .map_err(|e| format!("Inkling 2 drafter FP8 table {}: {e}", mtp_table_path.display()))?
        } else {
            BTreeMap::new()
        };
        let spec_rows = match &spec_cfg {
            Some(sc) => {
                let k = match (&sc.method, &mtp_cfg) {
                    (SpecMethod::Oracle { .. }, _) => sc.draft_k.iter().copied().max().unwrap_or(7),
                    (_, Some(c)) => inkling2_spec_draft_k(routed, c.block, &sc.draft_k),
                    _ => {
                        return Err(format!(
                            "Inkling 2: the '{}' drafter is not wired up for this family (mtp and the host oracle drafter are)",
                            sc.method_name()
                        ))
                    }
                };
                if k == 0 || k > 63 {
                    return Err(format!("Inkling 2: --draft-k {k} is outside 1..63"));
                }
                k + 1
            }
            None => 1,
        };

        let (max_pos, gen_eos) = match &gguf {
            Some(g) => (
                g.arch_kv("context_length").and_then(|v| v.as_u64()).unwrap_or(0),
                g.get_u64("tokenizer.ggml.eos_token_id")
                    .map(|e| vec![e as i32])
                    .unwrap_or_default(),
            ),
            None => read_model_limits(cfg),
        };
        let max_ctx = align_up(cfg.max_ctx.max(IK_CHUNK), IK_CHUNK);
        if max_pos > 0 && max_ctx > max_pos {
            return Err(format!(
                "--max-ctx {max_ctx} exceeds the model's context limit {max_pos}"
            ));
        }
        let max_chunks = max_ctx / IK_CHUNK;
        let mut eos_ids = spec.eos_token_ids.clone();
        for id in gen_eos {
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }
        if let Some(ik) = &spec.inkling2 {
            // padding ids are never emitted as text
            let _ = ik;
        }

        // Debug knobs (documented in `--help`).
        let apps_cut = std::env::var("GAUDIUM_IK_APPS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let step_prefill = step_prefill_from_env();
        let dump_dir = dump_dir_from_env();
        let mtp_dump_dir = mtp_dump_dir_from_env();
        // Debug: after a greedy request, its tokens are run again in passes of this many rows and
        // every row's logits are compared with the one-row step's, bit for bit.
        let verify_check = verify_check_from_env();
        let step_rows = verify_check.max(1).max(spec_rows);
        if mtp_cfg.is_some() && step_prefill {
            return Err("Inkling 2: the drafter needs the tiled prefill (GAUDIUM_IK_STEP_PREFILL leaves its context unwritten)".into());
        }

        // Configure kernel ELFs and the graph-compiler glue BEFORE SynapseAI is loaded.
        let kenv = KernelEnv::configure_from_dir(&cfg.kernels_dir)?;
        if !kenv.gc_kernel_path.contains(INKLING2_GLUE) {
            return Err(format!(
                "the Inkling 2 glue library {INKLING2_GLUE} is missing from {}",
                cfg.kernels_dir.display()
            ));
        }
        let mut elf_hashes = kenv.fingerprint_hashes(INKLING2_ELFS)?;
        if routed {
            elf_hashes.extend(kenv.fingerprint_hashes(INKLING2_ROUTED_ELFS)?);
        }
        if kv_fp8 {
            elf_hashes.extend(kenv.fingerprint_hashes(INKLING2_KV8_ELFS)?);
        }
        elf_hashes.push(kenv.glue_hash(INKLING2_GLUE)?);
        let vocab_out = spec.inkling2.as_ref().map_or(0, |ik| ik.unpadded_vocab);
        let vocab_pad = align_up(vocab_out, 128);
        let samp_kernels_ok = kenv.present_elfs.contains_key("GAUDIUM_IKSOFTCAP_ELF")
            && (mtp_cfg.is_none() || kenv.present_elfs.contains_key("GAUDIUM_IKMCAP_ELF"))
            && crate::engine::sampler::SAMPLER_ELFS
                .iter()
                .all(|e| kenv.present_elfs.contains_key(*e))
            && kenv.gc_kernel_path.contains("libgaudium_tpc.so");
        let samp_ready = crate::verified::ikr_sampler_vocab_ok(vocab_out, vocab_pad) && samp_kernels_ok;
        let samp_elf_hashes = if samp_ready {
            let mut h = elf_hashes.clone();
            h.extend(kenv.fingerprint_hashes(&["GAUDIUM_IKSOFTCAP_ELF"])?);
            h.extend(kenv.fingerprint_hashes(crate::engine::sampler::SAMPLER_ELFS)?);
            h.push(kenv.glue_hash("libgaudium_tpc.so")?);
            h
        } else {
            Vec::new()
        };
        let mtp_elf_hashes = if mtp_cfg.is_some() {
            let mut h = kenv.fingerprint_hashes(mtp::MTP_ELFS)?;
            h.push(kenv.glue_hash(INKLING2_GLUE)?);
            h
        } else {
            Vec::new()
        };
        let mtp_samp_elf_hashes = if mtp_cfg.is_some() && samp_ready {
            let mut h = mtp_elf_hashes.clone();
            h.extend(kenv.fingerprint_hashes(mtp::MTP_SAMP_ELFS)?);
            h.extend(kenv.fingerprint_hashes(crate::engine::sampler::SAMPLER_ELFS)?);
            h.push(kenv.glue_hash("libgaudium_tpc.so")?);
            h
        } else {
            Vec::new()
        };

        let lanes_n = cfg.lanes.max(1).min(crate::engine::MAX_LANES) as usize;
        let has_kind = spec_cfg.is_some();
        let draft_kind = spec_cfg
            .as_ref()
            .map_or(crate::verified::DraftKind::DkOther, |sc| sc.method.lane_kind());
        let lane_d = crate::verified::ln_lane_kind(has_kind, draft_kind, mtp_cfg.is_some());
        if lanes_n > 1
            && !crate::verified::ikl_lanes_admit(
                cfg.moe_lanes,
                cfg.fp8_calibrate,
                cfg.step.draft_fp8_calibrate.is_some(),
                step_prefill,
                verify_check,
                dump_dir.is_some(),
                mtp_dump_dir.is_some(),
                has_kind,
                draft_kind,
                lane_d,
            )
        {
            return Err(if !cfg.moe_lanes {
                "Inkling 2: --parallel > 1 was disabled for this model by --moe-lanes <id>=off"
                    .into()
            } else if crate::verified::ikl_single_stream_only(
                cfg.fp8_calibrate,
                cfg.step.draft_fp8_calibrate.is_some(),
                step_prefill,
                verify_check,
                dump_dir.is_some(),
                mtp_dump_dir.is_some(),
            ) {
                "Inkling 2: --parallel > 1 cannot run alongside --fp8-calibrate, --draft-fp8-calibrate, GAUDIUM_IK_STEP_PREFILL, GAUDIUM_IK_VERIFY_CHECK, GAUDIUM_IK_DUMP, or GAUDIUM_IK_MTP_DUMP".into()
            } else {
                "Inkling 2: --parallel > 1 only supports K=0 or the MTP block drafter (--spec mtp)".into()
            });
        }

        let (api, driver_version) = graph_shared::load_synapse()?;
        // `--build-cache`: SynapseAI without a device. Declared before every compiled recipe so
        // recipes drop before the session closes.
        let _compile_session = graph_shared::compile_session(&api, plan_only)?;
        let mut dev_opt = graph_shared::open_device(&api, cfg, plan_only)?;
        let live = LiveReporter::for_device(dev_opt.as_ref(), &cfg.model_dir);
        // `--profile-steps`: the trace buffer comes before the plan reads the free HBM
        let prof = crate::engine::prof_rt::open_prefill_only(
            dev_opt.as_mut(),
            &cfg.step.profile,
            lanes_n,
            "inkling2",
        )?;
        let (free_hbm, total_hbm) = graph_shared::hbm_info(dev_opt.as_ref())?;

        let cache = graph_shared::recipe_cache(cfg, plan_only);

        // vision: the image tower's share of the plan (none without image input; a GGUF
        // model's tower is the projector file beside it, none there: text only)
        let mut vision = vision::IkVision::plan(
            cfg,
            &IkDims::from_spec(&spec, IK_MAX_PREFILL_TILE)?,
            gguf.as_deref(),
        )?;

        // reuse: on with `--prefix-cache` > 0 (the debug modes that write rows out of order
        // keep it off); on multi-lane, HBM fallback may turn the second ring copy (`snap_on`)
        // off while keeping live-ring prefix reuse enabled.
        let reuse_on = cfg.prefix_slots > 0 && !step_prefill && verify_check == 0;

        // ---- Plan & compile core recipes, retrying smaller tiles if compiled workspace demands it ----
        let init_tile = crate::verified::ikr_prefill_tile(
            cfg.prefill_tile,
            routed,
            IK_ROUTED_MAX_PREFILL_TILE,
            IK_MAX_PREFILL_TILE,
        );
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
        let mut head_dims = IkDims::from_spec(&spec, init_tile.max(step_rows))?
            .with_routed(routed, layer_fmt.clone())
            .with_fp8(use_fp8)
            .with_kv_fp8(kv_fp8, max_ctx)?;
        if let Some(n) = apps_cut {
            head_dims.n_apps = n.clamp(1, head_dims.apps.len());
        }
        // step taps: what the NIC-core features and the capture ask of this load (a plan without
        // a device plans the buffers as if the cores answered)
        let tap_want = insight_rt::want(
            &head_dims,
            max_ctx,
            lanes_n,
            dev_opt.as_ref(),
            cfg.probes_file.as_deref(),
            cfg.steer_file.as_ref(),
        )?;
        let mut head = build_head_graph(&head_dims, &elf_hashes)
            .compile(Arc::clone(&api), &cache, &driver_version)
            .map_err(|e| format!("compile head: {e}"))?;
        note(&head);
        // vision: the tower's largest planned recipes, so the shared workspace covers them
        let vis_ws = match vision.as_mut() {
            Some(v) => v.compile_planned(&api, &cache, &driver_version, cfg.verbose)?,
            None => 0,
        };

        let check_single_fit = |total: u64| -> Result<(), String> {
            match &dev_opt {
                Some(dev) => dev
                    .check_plan_fits(total, HBM_HEADROOM_BYTES)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                None => Ok(()),
            }
        };
        let usable_opt = dev_opt
            .as_ref()
            .map(|_| free_hbm.saturating_sub(HBM_HEADROOM_BYTES));

        let mut assumed_ws = MIN_SHARED_WORKSPACE_BYTES;
        let mut snap_on = reuse_on;
        let mut ws_retries = 0usize;
        let (
            prefill_tile,
            dims,
            plan,
            mtp_geo,
            mtp_plan,
            lane_plan,
            weights_bytes,
            kv_bytes,
            ring_bytes,
            act_bytes,
            ws_bytes,
            mut step1,
            mut mtp_fold_recipe,
            batched_recipes,
            ledger,
            hits,
            built,
            max_ws,
        ) = loop {
            let (tile, dims, plan, mtp_geo, mtp_plan, lane_plan_ws0, next_snap_after_tile) =
                select_tile_for_ws(
                    &spec,
                    routed,
                    &layer_fmt,
                    use_fp8,
                    kv_fp8,
                    apps_cut,
                    &mtp_cfg,
                    mtp_layers_fp8,
                    mtp_head_fp8,
                    vision.as_ref(),
                    max_ctx,
                    max_chunks,
                    step_rows,
                    samp_ready,
                    lanes_n,
                    init_tile,
                    snap_on,
                    assumed_ws,
                    free_hbm,
                    dev_opt.is_some(),
                    &check_single_fit,
                    cfg.verbose,
                    tap_want.as_ref(),
                )?;
            snap_on = next_snap_after_tile;
            let prefill_tile = tile;
            if ws_retries == 0 {
                if use_fp8 {
                    fp8::check_trunk_act_table(&dims, &trunk_act, &act_path)?;
                }
                if let Some((ref g, _)) = mtp_geo {
                    if mtp_layers_fp8 {
                        mtp::check_mtp_act_table(g, &mtp_act, &mtp_table_path)?;
                    }
                }
                if cfg.verbose {
                    let moe_desc = if dims.routed {
                        let w4 = dims
                            .layer_fmt
                            .iter()
                            .filter(|f| matches!(f, packer::IkExpertFmt::W4))
                            .count();
                        let w8 = dims.layer_fmt.len() - w4;
                        format!("routed(W4x{w4},W8x{w8})")
                    } else {
                        "dense".to_string()
                    };
                    eprintln!(
                        "[gaudium] device=Gaudi2 driver={} HBM={:.2}/{:.2} GiB family=Inkling2 moe={} on_card_sampler={} weights={} kv={} layers={} applications={} (global={}, sliding={}) hidden={} heads={}q/{}kv experts={} (top {}) x {} window={} ring={} hist={} max_ctx={} ({} chunks) tile={}",
                        driver_version,
                        gib(free_hbm),
                        gib(total_hbm),
                        moe_desc,
                        samp_ready,
                        if dims.fp8 { "FP8" } else { "BF16" },
                        if dims.kv_fp8 { "FP8" } else { "BF16" },
                        dims.n_layers,
                        dims.n_apps,
                        dims.run_apps().iter().filter(|a| !a.sliding).count(),
                        dims.run_apps().iter().filter(|a| a.sliding).count(),
                        dims.hid,
                        dims.nh,
                        dims.nkv,
                        dims.ne,
                        dims.ek,
                        dims.ef,
                        dims.window,
                        dims.ring,
                        dims.hist,
                        max_ctx,
                        max_chunks,
                        prefill_tile,
                    );
                }
            }

            let step1 = try_build_step_graph(&dims, max_ctx, 1, 1, &elf_hashes)?
                .compile(Arc::clone(&api), &cache, &driver_version)
                .map_err(|e| format!("compile decode step (1 chunk): {e}"))?;
            note(&step1);
            let mut mtp_fold_recipe = match mtp_geo.as_ref() {
                Some((g, _)) if mtp::weights_fold_on_card(&g.c.weights)? => {
                    let r = mtp::build_fold_graph(g, &mtp_elf_hashes)
                        .compile(Arc::clone(&api), &cache, &driver_version)
                        .map_err(|e| format!("compile drafter fold: {e}"))?;
                    note(&r);
                    Some(r)
                }
                _ => None,
            };
            let buckets = crate::engine::graph_shared::step_buckets(max_chunks);
            let mut batched_recipes = match &lane_plan_ws0 {
                Some(lp) => Some(lanes::prepare_batched_recipes(
                    &api,
                    &cache,
                    &driver_version,
                    &dims,
                    max_ctx,
                    &buckets,
                    &elf_hashes,
                    &samp_elf_hashes,
                    mtp_geo.as_ref().map(|(g, _)| g),
                    &mtp_elf_hashes,
                    &mtp_samp_elf_hashes,
                    dims.routed.then_some(lp.routed_plan_cap),
                    spec_rows,
                    lanes_n,
                    samp_ready,
                    cfg.verbose,
                )?),
                None => None,
            };
            let mut max_ws = head
                .ws_size
                .max(step1.ws_size)
                .max(vis_ws)
                .max(mtp_fold_recipe.as_ref().map_or(0, |r| r.ws_size))
                .max(batched_recipes.as_ref().map_or(0, |b| b.max_ws));
            let mut hits = u64::from(head.from_cache) + u64::from(step1.from_cache);
            let mut built = 2u64 - hits;
            if let Some(r) = &mtp_fold_recipe {
                if r.from_cache {
                    hits += 1;
                } else {
                    built += 1;
                }
            }
            if let Some(b) = &batched_recipes {
                hits += b.hits;
                built += b.built;
            }
            if dev_opt.is_none() {
                batched_recipes = None;
                mtp_fold_recipe = None;
                let mut off_ws = max_ws;
                let mut vis_ws_off = 0u64;
                let mut compile_only = |gb: GraphBuilder, what: &str| -> Result<(), String> {
                    let r = gb
                        .compile(Arc::clone(&api), &cache, &driver_version)
                        .map_err(|e| format!("compile {what}: {e}"))?;
                    if r.from_cache {
                        hits += 1;
                    } else {
                        built += 1;
                    }
                    off_ws = off_ws.max(r.ws_size);
                    if cfg.verbose {
                        eprintln!(
                            "[gaudium] recipe {} cache_hit={} ws={:.2} MiB",
                            r.name,
                            r.from_cache,
                            mib(r.ws_size)
                        );
                    }
                    Ok(())
                };

                if samp_ready {
                    compile_only(
                        build_head_graph_samp(&dims, &samp_elf_hashes),
                        "sampled head",
                    )?;
                }
                let reqs = build_requests.unwrap_or(&[]);
                // Every (tile width, bucket) a prompt of up to `max_ctx` rows asks for from any
                // start, by the prefill's own tile picker (`ik_tile_at`): ladder widths, and the
                // smaller ladder tiles a tail at the context's end splits into.
                let mut keys = ik_prefill_keys(max_ctx, prefill_tile, max_chunks);
                let mut vis_tok_counts = Vec::new();
                for req in reqs {
                    let len = req.prompt.len() as u64;
                    keys.extend(crate::engine::prefill_shapes::walk(0, len, &|pos, left| {
                        let (tv, t, nch) = ik_tile_at(pos, left, prefill_tile, max_ctx, max_chunks);
                        (tv, (t, nch))
                    }));
                    for im in req.images {
                        if let Some(v) = vision.as_ref() {
                            let m = v.merge();
                            vis_tok_counts.push(((im.grid_h / m) * (im.grid_w / m)) as u64);
                        }
                    }
                }
                let tiles: std::collections::BTreeSet<u64> = keys.iter().map(|k| k.0).collect();
                let tiles_vec: Vec<u64> = tiles.iter().copied().collect();
                let kinds = dims.kinds();
                for &t in &tiles {
                    compile_only(
                        build_embed_graph(&dims, t, &elf_hashes),
                        &format!("embed T={t}"),
                    )?;
                    compile_only(
                        build_final_graph(&dims, t, &elf_hashes),
                        &format!("final T={t}"),
                    )?;
                    for &kind in kinds.iter().filter(|k| k.sliding) {
                        compile_only(
                            try_build_app_graph(&dims, kind, t, max_ctx, 0, &elf_hashes)?,
                            &format!("prefill {} T={t}", kind.tag()),
                        )?;
                    }
                }
                for &(t, b) in &keys {
                    for &kind in kinds.iter().filter(|k| !k.sliding) {
                        compile_only(
                            try_build_app_graph(&dims, kind, t, max_ctx, b, &elf_hashes)?,
                            &format!("prefill {} T={t} C={b}", kind.tag()),
                        )?;
                    }
                }
                crate::engine::prefill_shapes::report("inkling2", max_ctx, keys.len(), &[]);
                if let Some(v) = vision.as_ref() {
                    vis_ws_off = v.compile_offcard(
                        &api,
                        &cache,
                        &driver_version,
                        &cfg.vision_cache_sizes,
                        &vis_tok_counts,
                        &dims,
                        &tiles_vec,
                        &elf_hashes,
                        cfg.verbose,
                    )?;
                }
                let mut widths = vec![1, step_rows.max(1)];
                widths.dedup();
                for &b in &buckets {
                    for &rows in &widths {
                        compile_only(
                            try_build_step_graph(&dims, max_ctx, b, rows, &elf_hashes)?,
                            &format!("step ({rows} rows, {b} chunks)"),
                        )?;
                        if samp_ready {
                            compile_only(
                                try_build_step_graph_samp(
                                    &dims,
                                    max_ctx,
                                    b,
                                    rows,
                                    &samp_elf_hashes,
                                )?,
                                &format!("sampled step ({rows} rows, {b} chunks)"),
                            )?;
                        }
                    }
                }
                if let Some((ref g, _)) = mtp_geo {
                    let mut ctx_rows: Vec<u64> = tiles.into_iter().collect();
                    ctx_rows.push(spec_rows);
                    ctx_rows.sort_unstable();
                    ctx_rows.dedup();
                    for t in ctx_rows {
                        compile_only(
                            mtp::build_ctx_graph(g, t, &mtp_elf_hashes),
                            &format!("drafter ctx T={t}"),
                        )?;
                    }
                    for &b in &buckets {
                        compile_only(
                            mtp::build_block_graph(g, b, &mtp_elf_hashes),
                            &format!("drafter block C={b}"),
                        )?;
                        if samp_ready && !mtp_samp_elf_hashes.is_empty() {
                            compile_only(
                                mtp::build_block_graph_samp(g, b, &mtp_samp_elf_hashes),
                                &format!("drafter sampled block C={b}"),
                            )?;
                        }
                    }
                }
                drop(compile_only);
                max_ws = off_ws.max(vis_ws_off);
            } else if cfg.verbose {
                eprintln!(
                    "[gaudium] core recipes ready in {:.2}s (max_ws={:.2} MiB)",
                    t_comp.elapsed().as_secs_f64(),
                    mib(max_ws)
                );
            }

            // ---- Exact arena sizes, final fit check (shrinking prefill tile if compiled ws requires it) ----
            let ws_bytes = checked_align256(max_ws.max(assumed_ws))?;
            let weights_bytes = plan.weights_bytes();
            let kv_bytes = plan.kv_bytes();
            let ring_bytes = plan.ring_bytes();
            let act_bytes = plan.act_bytes();

            if let Some(usable) = usable_opt {
                let raw_fits = if lane_plan_ws0.is_some() {
                    let lp_check = lanes::IkLanePlan::try_build(
                        &dims,
                        &plan,
                        max_ctx,
                        max_chunks,
                        ws_bytes,
                        vision.as_ref(),
                        mtp_plan.as_ref().zip(mtp_geo.as_ref().map(|(g, _)| g)),
                        samp_ready,
                        step_rows,
                        lanes_n,
                        snap_on,
                    )?;
                    lp_check.check_fit(usable, max_ctx).is_ok()
                } else {
                    let led = try_load_ledger(
                        &plan,
                        ws_bytes,
                        vision.as_ref().map(vision::IkVision::memory_plan),
                        mtp_plan.as_ref().zip(mtp_geo.as_ref().map(|(g, _)| g)),
                        snap_on,
                    )?;
                    dev_opt
                        .as_ref()
                        .expect("usable_opt guarantees dev")
                        .check_plan_fits(led.total_bytes(), HBM_HEADROOM_BYTES)
                        .is_ok()
                };
                if !raw_fits
                    && ws_bytes > assumed_ws
                    && ws_retries < 8
                    && (prefill_tile > IK_MIN_PREFILL_TILE || (lanes_n > 1 && snap_on))
                {
                    if cfg.verbose {
                        eprintln!(
                            "[gaudium] inkling2: compiled ws {:.2} MiB exceeds initial tile estimate at tile={prefill_tile}; retrying tile selection",
                            mib(ws_bytes)
                        );
                    }
                    assumed_ws = ws_bytes;
                    ws_retries += 1;
                    drop(batched_recipes);
                    drop(mtp_fold_recipe);
                    drop(step1);
                    continue;
                }
            }

            let lane_plan = if lane_plan_ws0.is_some() {
                let (lp, next_snap) = finalize_multilane_plan(
                    &dims,
                    &plan,
                    max_ctx,
                    max_chunks,
                    ws_bytes,
                    vision.as_ref(),
                    mtp_plan.as_ref().zip(mtp_geo.as_ref().map(|(g, _)| g)),
                    samp_ready,
                    step_rows,
                    lanes_n,
                    snap_on,
                    usable_opt,
                )?;
                snap_on = next_snap;
                Some(lp)
            } else {
                None
            };
            let ledger = match &lane_plan {
                Some(lp) => lp.record_ledger(
                    &plan,
                    ws_bytes,
                    vision.as_ref().map(vision::IkVision::memory_plan),
                    mtp_plan.as_ref().zip(mtp_geo.as_ref().map(|(g, _)| g)),
                ),
                None => try_load_ledger(
                    &plan,
                    ws_bytes,
                    vision.as_ref().map(vision::IkVision::memory_plan),
                    mtp_plan.as_ref().zip(mtp_geo.as_ref().map(|(g, _)| g)),
                    snap_on,
                )?,
            };
            break (
                prefill_tile,
                dims,
                plan,
                mtp_geo,
                mtp_plan,
                lane_plan,
                weights_bytes,
                kv_bytes,
                ring_bytes,
                act_bytes,
                ws_bytes,
                step1,
                mtp_fold_recipe,
                batched_recipes,
                ledger,
                hits,
                built,
                max_ws,
            );
        };
        let planned_total = ledger.total_bytes();
        let (_, _, ring_arena_bytes, _, _) = ledger.breakdown();

        let (lw, lkv, lck, lsc, lot) = ledger.breakdown();
        let hbm_bytes = [lw, lkv, lck, lsc, lot];
        let mem_report = build_mem_report_with_lanes(
            &plan,
            ws_bytes,
            vision.as_ref().map(vision::IkVision::memory_plan),
            mtp_plan.as_ref().zip(mtp_geo.as_ref().map(|(g, _)| g)),
            snap_on,
            &model_name,
            &dims,
            max_ctx,
            prefill_tile,
            step_rows,
            lane_plan.as_ref(),
        );
        let mem_report_ok = mem_report.matches_plan(planned_total);

        let Some(mut dev) = dev_opt else {
            drop(head);
            drop(step1);
            eprintln!(
                "[gaudium] build-cache: HBM plan {:.2} GiB (lanes={lanes_n}, tile={prefill_tile}, weights {:.2}, global KV {:.2}, rings {:.2}, acts {:.2}, ws {:.2} MiB); card not opened",
                gib(planned_total),
                gib(hbm_bytes[0]),
                gib(hbm_bytes[1]),
                gib(hbm_bytes[2]),
                gib(hbm_bytes[3]),
                mib(hbm_bytes[4]),
            );
            if mem_report_ok {
                mem_report.log_plan();
            }
            eprintln!(
                "[gaudium] build-cache: {} recipes ({hits} cached, {built} built, max_ws={:.2} MiB) in {:.1}s",
                hits + built,
                mib(max_ws),
                t_start.elapsed().as_secs_f64()
            );
            return Ok(None);
        };

        if let Some(lp) = &lane_plan {
            let usable = free_hbm.saturating_sub(HBM_HEADROOM_BYTES);
            lp.check_fit(usable, max_ctx)?;
        } else {
            dev.check_plan_fits(planned_total, HBM_HEADROOM_BYTES)
                .map_err(|e| format!("HBM plan check failed: {e}"))?;
        }
        if cfg.verbose {
            eprintln!(
                "[gaudium] HBM plan fits: total={:.2} GiB of {:.2} GiB free | weights={:.2} GiB, global_kv={:.2} GiB, rings={:.2} GiB, acts={:.2} GiB (step {:.1} MiB, prefill scratch {:.1} MiB), ws={:.2} MiB",
                gib(planned_total),
                gib(free_hbm),
                gib(weights_bytes),
                gib(kv_bytes),
                gib(ring_arena_bytes),
                gib(act_bytes),
                mib(IkPlan::sum(&plan.step_acts)),
                mib(IkPlan::sum(&plan.pf_scratch)),
                mib(ws_bytes),
            );
            if mem_report_ok {
                for line in mem_report.log_lines() {
                    eprintln!("[gaudium] {line}");
                }
            }
        }

        // each buffer as the plan counted it (`verified::ikh_buf_bytes`, in the same unit)
        let unit = crate::verified::ikh_buf_unit();
        let suballoc = |arena: &mut HbmArena, bytes: u64| -> Result<u64, String> {
            let planned = crate::verified::ikh_buf_bytes(bytes)
                .ok_or_else(|| format!("arena suballoc: {bytes} bytes overflow u64 when rounded"))?;
            let (addr, _off) = arena
                .suballoc(planned, unit)
                .map_err(|e| format!("arena suballoc: {e}"))?;
            Ok(addr)
        };

        let mut weights_arena = dev
            .alloc_arena(weights_bytes, HbmCat::CatWeights, "ik_weights_arena")
            .map_err(|e| format!("alloc weights arena: {e}"))?;
        let mut weights_addr = BTreeMap::new();
        for (name, &bytes) in &plan.weights {
            weights_addr.insert(name.clone(), suballoc(&mut weights_arena, bytes)?);
        }
        let mut act_arena = dev
            .alloc_arena(act_bytes, HbmCat::CatScratch, "ik_act_arena")
            .map_err(|e| format!("alloc act arena: {e}"))?;
        let mut step_act_addr = BTreeMap::new();
        for (name, &bytes) in &plan.step_acts {
            step_act_addr.insert(name.clone(), (suballoc(&mut act_arena, bytes)?, bytes));
        }
        // step taps: each buffer a NIC core reads lies in one of its address windows
        insight_rt::place_pairs(&plan.tap_lens, &mut step_act_addr)?;
        let mut pf_scratch = BTreeMap::new();
        for (name, &bytes) in &plan.pf_scratch {
            pf_scratch.insert(name.clone(), suballoc(&mut act_arena, bytes)?);
        }
        let mut pf_buf = Vec::with_capacity(plan.pf_bufs);
        for _ in 0..plan.pf_bufs {
            pf_buf.push(suballoc(&mut act_arena, plan.pf_x_bytes)?);
        }
        let mut pf_dummy = Vec::with_capacity(PF_DUMMIES);
        for _ in 0..PF_DUMMIES {
            pf_dummy.push(suballoc(&mut act_arena, plan.pf_x_bytes)?);
        }
        let pf_hfin = suballoc(&mut act_arena, plan.pf_x_bytes)?;
        let pf_ids = suballoc(&mut act_arena, plan.pf_ids_bytes)?;
        let pf_cursor = suballoc(&mut act_arena, CURSOR_BYTES)?;
        let (buf_of_src, _) =
            source_buffers_keep(&dims.wires[..dims.n_apps], dims.fin_states(), &dims.keep_srcs);

        let n_apps = dims.n_apps;
        let (kv_addr, reuse, mut mtp_state, mut lanes_rt) = if let Some(lp) = lane_plan {
            let mut mtp_base_addr = BTreeMap::new();
            if let Some((_, _)) = &mtp_geo {
                let mp = mtp_plan.as_ref().expect("mtp_plan");
                let mut mwa = dev
                    .alloc_arena(
                        mp.weights_bytes().max(256),
                        HbmCat::CatWeights,
                        "ikd_weights_arena",
                    )
                    .map_err(|e| format!("alloc drafter weights arena: {e}"))?;
                for (name, &bytes) in &mp.weights {
                    mtp_base_addr.insert(name.clone(), suballoc(&mut mwa, bytes)?);
                }
                let shared_act_sz = lanes::sum_aligned(lp.mtp_shared_acts.values().copied())?;
                if shared_act_sz > 0 {
                    let mut msa = dev
                        .alloc_arena(shared_act_sz, HbmCat::CatScratch, "ikd_shared_act_arena")
                        .map_err(|e| format!("alloc drafter shared act arena: {e}"))?;
                    for (name, &bytes) in &lp.mtp_shared_acts {
                        mtp_base_addr.insert(name.clone(), suballoc(&mut msa, bytes)?);
                    }
                }
            }

            let batched_shared_sz = lanes::sum_aligned(lp.batched_shared_acts.values().copied())?;
            let mut shared_acts = BTreeMap::new();
            if batched_shared_sz > 0 {
                let mut bsa = dev
                    .alloc_arena(
                        batched_shared_sz,
                        HbmCat::CatScratch,
                        "ik_lanes_shared_arena",
                    )
                    .map_err(|e| format!("alloc batched shared arena: {e}"))?;
                for (name, &bytes) in &lp.batched_shared_acts {
                    shared_acts.insert(name.clone(), (suballoc(&mut bsa, bytes)?, bytes));
                }
            }
            insight_rt::place_pairs(&lp.tap_lens, &mut shared_acts)
                .map_err(|e| format!("lanes: {e}"))?;

            let mut bufs = Vec::with_capacity(lanes_n);
            for lane in 0..lanes_n {
                let mut lane_kv_addr = BTreeMap::new();
                let mut lane_mtp_addr = BTreeMap::new();
                if lp.kv_arena_bytes > 0 {
                    let mut kva = dev
                        .alloc_arena(
                            lp.kv_arena_bytes,
                            HbmCat::CatKv,
                            &format!("ik_lane_kv_l{lane}"),
                        )
                        .map_err(|e| format!("alloc lane {lane} KV arena: {e}"))?;
                    for (name, &bytes) in &plan.kv {
                        lane_kv_addr.insert(name.clone(), (suballoc(&mut kva, bytes)?, bytes));
                    }
                    if mtp_geo.is_some() {
                        let mp = mtp_plan.as_ref().expect("mtp_plan");
                        for (name, &bytes) in &mp.state {
                            lane_mtp_addr.insert(name.clone(), suballoc(&mut kva, bytes)?);
                        }
                    }
                    if kva.used() != lp.kv_arena_bytes {
                        return Err(format!(
                            "lane {lane} KV arena used {} bytes where the plan has {}",
                            kva.used(),
                            lp.kv_arena_bytes
                        ));
                    }
                } else if !plan.kv.is_empty()
                    || mtp_plan.as_ref().is_some_and(|mp| !mp.state.is_empty())
                {
                    return Err(format!(
                        "lane {lane} KV arena planned 0 bytes with non-empty KV state"
                    ));
                }

                let mut lane_reuse = reuse::IkReuse::new_with_snap(
                    reuse_on,
                    lp.snap_on,
                    dims.ring,
                    dims.window,
                    dims.hist,
                    dims.taps,
                );
                if lp.ring_arena_bytes > 0 {
                    let mut ra = dev
                        .alloc_arena(
                            lp.ring_arena_bytes,
                            HbmCat::CatCheckpoints,
                            &format!("ik_ring_l{lane}"),
                        )
                        .map_err(|e| format!("alloc lane {lane} ring arena: {e}"))?;
                    for (name, &bytes) in &plan.rings {
                        lane_kv_addr.insert(name.clone(), (suballoc(&mut ra, bytes)?, bytes));
                    }
                    if reuse_on {
                        let (lo, used) = (ra.base(), ra.used());
                        if used != lp.trunk_rings_bytes {
                            return Err(format!(
                                "lane {lane} ring arena holds {used} bytes where the plan has {}",
                                lp.trunk_rings_bytes
                            ));
                        }
                        let copy = if lp.snap_on {
                            suballoc(&mut ra, lp.trunk_rings_bytes)?
                        } else {
                            0
                        };
                        lane_reuse.bind(lo, lp.trunk_rings_bytes, copy);
                    } else if lp.snap_on {
                        suballoc(&mut ra, lp.trunk_rings_bytes)?;
                    }

                    if let Some((ref g, _)) = mtp_geo {
                        let mp = mtp_plan.as_ref().expect("mtp_plan");
                        if reuse_on {
                            lane_reuse.with_drafter(g.ring, g.c.window);
                            for (name, bytes) in mp.rings(g) {
                                let copy = if lp.snap_on {
                                    suballoc(&mut ra, bytes)?
                                } else {
                                    0
                                };
                                lane_reuse.bind(lane_mtp_addr[&name], bytes, copy);
                            }
                        } else if lp.snap_on {
                            for (_, bytes) in mp.rings(g) {
                                suballoc(&mut ra, bytes)?;
                            }
                        }
                    }
                    if ra.used() != lp.ring_arena_bytes {
                        return Err(format!(
                            "lane {lane} ring arena used {} bytes where the plan has {}",
                            ra.used(),
                            lp.ring_arena_bytes
                        ));
                    }
                } else if !plan.rings.is_empty()
                    || mtp_geo.as_ref().is_some_and(|(g, _)| {
                        !mtp_plan.as_ref().expect("mtp_plan").rings(g).is_empty()
                    })
                {
                    return Err(format!(
                        "lane {lane} ring arena planned 0 bytes with non-empty rings"
                    ));
                }

                let mut cursor = 0u64;
                let mut samp_f = 0u64;
                let mut samp_i = 0u64;
                if lp.io_arena_bytes > 0 {
                    let mut ioa = dev
                        .alloc_arena(
                            lp.io_arena_bytes,
                            HbmCat::CatScratch,
                            &format!("ik_lane_io_l{lane}"),
                        )
                        .map_err(|e| format!("alloc lane {lane} I/O arena: {e}"))?;
                    if lp.mt_c3_bytes > 0 {
                        let mp = mtp_plan.as_ref().expect("mtp_plan");
                        lane_mtp_addr.insert(
                            "mt_c3".to_string(),
                            suballoc(&mut ioa, mp.acts["mt_c3"])?,
                        );
                    }
                    for (name, bytes) in &lp.io_items {
                        let addr = suballoc(&mut ioa, *bytes)?;
                        match name.as_str() {
                            "cursor" => cursor = addr,
                            crate::engine::sampler::SAMP_F => samp_f = addr,
                            crate::engine::sampler::SAMP_I => samp_i = addr,
                            _ => {
                                lane_mtp_addr.insert(name.clone(), addr);
                            }
                        }
                    }
                    if ioa.used() != lp.io_arena_bytes {
                        return Err(format!(
                            "lane {lane} I/O arena used {} bytes where the plan has {}",
                            ioa.used(),
                            lp.io_arena_bytes
                        ));
                    }
                } else if lp.mt_c3_bytes > 0 || !lp.io_items.is_empty() {
                    return Err(format!(
                        "lane {lane} I/O arena planned 0 bytes with non-empty I/O items"
                    ));
                }
                bufs.push(lanes::IkLaneBufs {
                    kv_addr: lane_kv_addr,
                    reuse: lane_reuse,
                    pf_prepared: (0..n_apps).map(|_| None).collect(),
                    cursor,
                    samp_f,
                    samp_i,
                    mtp_addr: lane_mtp_addr,
                    mtp_fidx: 0,
                });
            }

            let active_kv = std::mem::take(&mut bufs[0].kv_addr);
            let active_reuse = std::mem::replace(
                &mut bufs[0].reuse,
                reuse::IkReuse::new_with_snap(
                    false,
                    false,
                    dims.ring,
                    dims.window,
                    dims.hist,
                    dims.taps,
                ),
            );
            let mtp_state = match (mtp_geo, mtp_plan) {
                (Some((g, taps)), Some(mp)) => {
                    let mut st = mtp::MtpState::new(
                        g,
                        taps,
                        mtp_elf_hashes,
                        mtp_samp_elf_hashes,
                        mp,
                    );
                    for (name, addr) in mtp_base_addr {
                        st.set_addr(&name, addr);
                    }
                    for (name, lane_addr) in &mut bufs[0].mtp_addr {
                        let v = *lane_addr;
                        *lane_addr = 0;
                        st.set_addr(name, v);
                    }
                    Some(st)
                }
                _ => None,
            };
            let rt = lanes::IkLaneRt {
                n: lanes_n,
                active: 0,
                table: crate::core::lanes::LaneTable::new(lanes_n),
                plan: lp,
                bufs,
                shared_acts,
                step_recipes: HashMap::new(),
                mtp_ctx_recipes: HashMap::new(),
                mtp_blk_recipes: HashMap::new(),
                drain_failed: false,
            };
            (active_kv, active_reuse, mtp_state, Some(rt))
        } else {
            let mut kv_arena = dev
                .alloc_arena(kv_bytes.max(256), HbmCat::CatKv, "ik_global_kv_arena")
                .map_err(|e| format!("alloc global KV arena: {e}"))?;
            let mut ring_arena = dev
                .alloc_arena(
                    ring_arena_bytes.max(256),
                    HbmCat::CatCheckpoints,
                    "ik_ring_arena",
                )
                .map_err(|e| format!("alloc ring arena: {e}"))?;
            let mut kv_addr = BTreeMap::new();
            for (name, &bytes) in &plan.kv {
                kv_addr.insert(name.clone(), (suballoc(&mut kv_arena, bytes)?, bytes));
            }
            for (name, &bytes) in &plan.rings {
                kv_addr.insert(name.clone(), (suballoc(&mut ring_arena, bytes)?, bytes));
            }
            // reuse: the copy of the rings lies behind them
            let mut reuse = reuse::IkReuse::new_with_snap(
                reuse_on,
                snap_on,
                dims.ring,
                dims.window,
                dims.hist,
                dims.taps,
            );
            if reuse_on {
                let (lo, used) = (ring_arena.base(), ring_arena.used());
                if used != ring_bytes {
                    return Err(format!(
                        "ring arena holds {used} bytes where the plan has {ring_bytes}"
                    ));
                }
                let copy = if snap_on {
                    suballoc(&mut ring_arena, ring_bytes)?
                } else {
                    0
                };
                reuse.bind(lo, ring_bytes, copy);
            }
            // the drafter's weights, context state and activations: arenas of their own
            let mtp_state = match (mtp_geo, mtp_plan) {
                (Some((g, taps)), Some(mp)) => {
                    let mut st = mtp::MtpState::new(
                        g,
                        taps,
                        mtp_elf_hashes,
                        mtp_samp_elf_hashes,
                        mp.clone(),
                    );
                    let mut arenas = [
                        dev.alloc_arena(
                            mp.weights_bytes().max(256),
                            HbmCat::CatWeights,
                            "ikd_weights_arena",
                        )
                        .map_err(|e| format!("alloc drafter weights arena: {e}"))?,
                        dev.alloc_arena(
                            mp.state_bytes().max(256),
                            HbmCat::CatKv,
                            "ikd_state_arena",
                        )
                        .map_err(|e| format!("alloc drafter state arena: {e}"))?,
                        dev.alloc_arena(
                            mp.act_bytes().max(256),
                            HbmCat::CatScratch,
                            "ikd_act_arena",
                        )
                        .map_err(|e| format!("alloc drafter act arena: {e}"))?,
                    ];
                    for (arena, map) in arenas.iter_mut().zip([&mp.weights, &mp.state, &mp.acts]) {
                        for (name, &bytes) in map {
                            st.set_addr(name, suballoc(arena, bytes)?);
                        }
                    }
                    if cfg.verbose {
                        eprintln!(
                            "[gaudium] inkling2 drafter: {} layers, block {}, ring {} slots; HBM weights {:.1} MiB, context state {:.1} MiB, activations {:.1} MiB",
                            st.g.c.local.len(),
                            st.g.c.block,
                            st.g.ring,
                            mib(mp.weights_bytes()),
                            mib(mp.state_bytes()),
                            mib(mp.act_bytes())
                        );
                    }
                    Some(st)
                }
                _ => None,
            };
            // reuse: a drafter's context rings are bounded state too
            if let (true, Some(st)) = (reuse_on, mtp_state.as_ref()) {
                reuse.with_drafter(st.g.ring, st.g.c.window);
                for (name, bytes) in st.plan.rings(&st.g) {
                    let copy = if snap_on {
                        suballoc(&mut ring_arena, bytes)?
                    } else {
                        0
                    };
                    reuse.bind(st.addr(&name), bytes, copy);
                }
            }
            (kv_addr, reuse, mtp_state, None)
        };
        if let Some(v) = vision.as_mut() {
            v.allocate(&mut dev)?;
        }

        dev.seal_with_shared_workspace(ws_bytes)
            .map_err(|e| format!("seal HBM allocations: {e}"))?;
        // the five ledger categories: weights, global K / V, rings, activations, workspace
        let (lw, lkv, lck, lsc, lot) = ledger.breakdown();
        let hbm_bytes = [lw, lkv, lck, lsc, lot];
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
        if let Some(ref mut r) = mtp_fold_recipe {
            r.bind_shared_workspace(&dev)
                .map_err(|e| format!("bind drafter fold ws: {e}"))?;
        }
        if let (Some(rt), Some(mut prepared)) = (lanes_rt.as_mut(), batched_recipes) {
            for r in prepared.step.values_mut() {
                r.bind_shared_workspace(&dev)
                    .map_err(|e| format!("bind batched step ws: {e}"))?;
            }
            for r in prepared.mtp_ctx.values_mut() {
                r.bind_shared_workspace(&dev)
                    .map_err(|e| format!("bind batched MTP ctx ws: {e}"))?;
            }
            for r in prepared.mtp_blk.values_mut() {
                r.bind_shared_workspace(&dev)
                    .map_err(|e| format!("bind batched MTP block ws: {e}"))?;
            }
            rt.step_recipes = prepared.step;
            rt.mtp_ctx_recipes = prepared.mtp_ctx;
            rt.mtp_blk_recipes = prepared.mtp_blk;
        }

        // ---- Upload weights and tables from the mmap'd checkpoint ----
        let t_up = Instant::now();
        let packer = packer::IkPacker::new(source, &dims, max_ctx);
        let cache_dir = crate::engine::fp8_pack::cache_dir_of(cfg);
        let fp8_packer = dims
            .fp8
            .then(|| fp8::IkFp8Packer::new(&packer, &dims, trunk_act, cache_dir.clone()));
        let mut stage_keep = Some(
            dev.alloc_pinned(STAGE_BUF_BYTES)
                .map_err(|e| format!("alloc pinned upload stage: {e}"))?,
        );
        let upload_res: Result<(), String> = (|| {
            let stage_upload = stage_keep.as_mut().expect("stage_keep");
            let mut uploaded_bytes = 0u64;
            for (name, &addr) in &weights_addr {
                let expected = plan.weights[name];
                let data = match &fp8_packer {
                    Some(fp) => fp.pack(name)?,
                    None => packer.pack(name)?,
                };
                if data.len() as u64 != expected {
                    return Err(format!(
                        "weight '{name}' packed size {} != graph tensor size {expected}",
                        data.len()
                    ));
                }
                dev.upload_h2d_chunked(&data, addr, stage_upload)
                    .map_err(|e| format!("upload weight '{name}': {e}"))?;
                uploaded_bytes += expected;
            }
            if let Some(fp) = &fp8_packer {
                if cfg.verbose {
                    let st = fp.stats();
                    eprintln!(
                        "[gaudium] inkling2 FP8 weights: {} matrices ({} from cache), {:.2}M codes in {:.2}s",
                        st.matrices,
                        st.from_cache,
                        st.codes as f64 / 1e6,
                        st.seconds
                    );
                }
            }
            // vision: the tower's weights (the checkpoint's safetensors, or the projector file)
            if let Some(v) = vision.as_mut() {
                uploaded_bytes += v.upload_weights(&dev, &cfg.model_dir, stage_upload)?;
            }
            if cfg.verbose {
                let dt = t_up.elapsed().as_secs_f64();
                eprintln!(
                    "[gaudium] uploaded {:.2} GiB weights in {:.2}s ({:.2} GiB/s)",
                    gib(uploaded_bytes),
                    dt,
                    gib(uploaded_bytes) / dt.max(1e-6),
                );
            }

            // ---- Zero the K / V state and the history rings once: a masked key must be a finite number ----
            stage_upload.as_mut_slice().fill(0);
            let t_zero = Instant::now();
            for &(addr, bytes) in kv_addr.values() {
                dev.zero_hbm_chunked(addr, bytes, stage_upload)
                    .map_err(|e| format!("zero K/V state: {e}"))?;
            }
            if let Some(rt) = &lanes_rt {
                for b in &rt.bufs[1..] {
                    for &(addr, bytes) in b.kv_addr.values() {
                        dev.zero_hbm_chunked(addr, bytes, stage_upload)
                            .map_err(|e| format!("zero lane K/V state: {e}"))?;
                    }
                }
            }
            if cfg.verbose {
                eprintln!(
                    "[gaudium] zeroed {:.2} GiB of K/V state across {} lane(s) in {:.2}s; total init {:.2}s",
                    gib((kv_bytes + ring_bytes) * (lanes_n as u64)),
                    lanes_n,
                    t_zero.elapsed().as_secs_f64(),
                    t_start.elapsed().as_secs_f64()
                );
            }
            Ok(())
        })();
        if let Err(e) = upload_res {
            if dev.sync_all().is_err() {
                if let Some(s) = stage_keep.as_mut() {
                    s.leak_for_device_teardown();
                }
                if let Some(v) = vision.as_mut() {
                    v.leak_pinned_for_device_teardown();
                    v.leak_recipes_for_device_teardown();
                }
                head.leak_for_device_teardown();
                step1.leak_for_device_teardown();
                if let Some(r) = mtp_fold_recipe.as_mut() {
                    r.leak_for_device_teardown();
                }
                if let Some(m) = mtp_state.as_mut() {
                    m.leak_recipes_for_device_teardown();
                }
                if let Some(rt) = lanes_rt.as_mut() {
                    rt.leak_recipes_for_device_teardown();
                }
                dev.mark_undrained();
            }
            drop(stage_keep);
            drop(lanes_rt);
            drop(mtp_state);
            drop(vision);
            drop(mtp_fold_recipe);
            drop(step1);
            drop(head);
            drop(dev);
            return Err(e);
        }

        let stage_io_bytes = ((dims.vocab_pad as usize) * 2)
            .max((prefill_tile as usize) * 4)
            .max(16 * 1024 * 1024);
        let stage_io = match dev.alloc_pinned(stage_io_bytes) {
            Ok(s) => s,
            Err(e) => {
                if dev.sync_all().is_err() {
                    if let Some(s) = stage_keep.as_mut() {
                        s.leak_for_device_teardown();
                    }
                    if let Some(v) = vision.as_mut() {
                        v.leak_pinned_for_device_teardown();
                        v.leak_recipes_for_device_teardown();
                    }
                    head.leak_for_device_teardown();
                    step1.leak_for_device_teardown();
                    if let Some(r) = mtp_fold_recipe.as_mut() {
                        r.leak_for_device_teardown();
                    }
                    if let Some(m) = mtp_state.as_mut() {
                        m.leak_recipes_for_device_teardown();
                    }
                    if let Some(rt) = lanes_rt.as_mut() {
                        rt.leak_recipes_for_device_teardown();
                    }
                    dev.mark_undrained();
                }
                drop(stage_keep);
                drop(lanes_rt);
                drop(mtp_state);
                drop(vision);
                drop(mtp_fold_recipe);
                drop(step1);
                drop(head);
                drop(dev);
                return Err(format!("alloc pinned io stage: {e}"));
            }
        };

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
            step_prefill,
            dump_dir,
            verify_check,
            draft: spec_cfg,
            spec_rows,
            requests: 0,
            reuse,
            head,
            head_samp: None,
            step_recipes: BTreeMap::new(),
            step_samp_recipes: BTreeMap::new(),
            step_fb: BTreeMap::new(),
            step_samp_fb: BTreeMap::new(),
            step_k0_pipeline: cfg.step.k0_pipeline,
            samp_check_rows: 0,
            samp_check_bad: 0,
            step_k0_hold: cfg.step.k0_hold,
            embed_recipes: HashMap::new(),
            final_recipes: HashMap::new(),
            app_recipes: HashMap::new(),
            pf_prepared: (0..n_apps).map(|_| None).collect(),
            mtp: mtp_state,
            cal: cfg
                .fp8_calibrate
                .then(crate::engine::fp8_graph::ActCalibrator::new),
            lanes: lanes_rt,
            insight: None,
            breaker: None,
            stage_io,
            vision,
            weights_addr,
            kv_addr,
            step_act_addr,
            pf_scratch,
            pf_buf,
            pf_dummy,
            buf_of_src,
            pf_ids,
            pf_cursor,
            pf_hfin,
            hbm_bytes,
            live,
            prof,
            dev,
        };
        let post_init: Result<(), String> = (|| {
            let prepared = engine.prepare_step(&step1)?;
            engine.step_recipes.insert((1, 1), (step1, prepared));
            // step taps: the features' threads start once the buffers are sealed
            if let Some(w) = engine.dims.insight.clone() {
                engine.insight = Some(insight_rt::build(&engine, &w, cfg.verbose)?);
            }
            if engine.samp_ready {
                engine.write_i32_scalar(
                    engine.step_act_addr[crate::engine::sampler::SAMP_RSEL].0,
                    0,
                )?;
            }
            if let (Some(st), Some(cal_path)) = (
                engine.mtp.as_mut(),
                cfg.step.draft_fp8_calibrate.as_ref(),
            ) {
                st.calib = Some((
                    cal_path.clone(),
                    crate::engine::fp8_graph::ActCalibrator::new(),
                ));
            }
            if engine.mtp.is_some() {
                let stage_ref = stage_keep.as_mut().expect("stage_keep");
                let t_m = Instant::now();
                let dims_for_mtp = engine.dims.clone();
                let trunk_head = packer::IkPacker::new(source, &dims_for_mtp, engine.max_ctx);
                engine.mtp_init(
                    &cfg.model_dir,
                    stage_ref,
                    mtp_act,
                    cache_dir.as_deref(),
                    Some(&trunk_head),
                    mtp_fold_recipe.as_ref(),
                )?;
                if engine.lanes.is_some() {
                    let mut zero_extents = Vec::new();
                    {
                        let rt = engine.lanes.as_ref().expect("lanes");
                        let st = engine.mtp_ref();
                        for b in &rt.bufs[1..] {
                            for (name, &bytes) in &st.plan.state {
                                zero_extents.push((b.mtp_addr[name], bytes));
                            }
                        }
                    }
                    stage_ref.as_mut_slice().fill(0);
                    for (addr, bytes) in zero_extents {
                        engine
                            .dev
                            .zero_hbm_chunked(addr, bytes, stage_ref)
                            .map_err(|e| format!("zero lane drafter state: {e}"))?;
                    }
                }
                if cfg.verbose {
                    eprintln!(
                        "[gaudium] inkling2 drafter weights uploaded and folded in {:.2}s",
                        t_m.elapsed().as_secs_f64()
                    );
                }
            }
            Ok(())
        })();
        if let Err(e) = post_init {
            if engine.dev.sync_all().is_err() {
                if let Some(s) = stage_keep.as_mut() {
                    s.leak_for_device_teardown();
                }
                if let Some(r) = mtp_fold_recipe.as_mut() {
                    r.leak_for_device_teardown();
                }
                engine.preserve_resources_for_teardown();
            }
            drop(stage_keep);
            drop(mtp_fold_recipe);
            drop(engine);
            return Err(e);
        }
        drop(stage_keep);
        engine.live.set_phase("idle", "ready");
        crate::hostmem::trim_allocator_heap();
        Ok(Some(engine))
    }

    pub fn fp8_calibration(&self) -> Option<crate::engine::fp8_graph::ActCalibrator> {
        self.cal.clone()
    }

    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    pub fn max_ctx(&self) -> u64 {
        self.max_ctx
    }

    /// The prefill tile the memory plan settled on.
    pub fn prefill_tile(&self) -> u64 {
        self.prefill_tile
    }

    pub fn live_profile(&self) -> crate::live_report::ProfileHandle {
        self.live.profile_handle()
    }

    pub(super) fn synapse_device_id(&self) -> u32 {
        self.dev.device_id()
    }

    /// Exact 5-category HBM ledger bytes `[weights, global KV, rings, activations, workspace]`.
    pub fn hbm_bytes(&self) -> [u64; 5] {
        self.hbm_bytes
    }

    pub fn lanes(&self) -> usize {
        self.lanes.as_ref().map_or(1, |rt| rt.n)
    }

    /// Whether a failed stream drain or abandoned staging allocation left device state unsafe to reuse.
    pub fn is_poisoned(&self) -> bool {
        self.dev.is_undrained()
            || self.stage_io.is_empty()
            || self.lanes.as_ref().is_some_and(|rt| rt.drain_failed)
    }

    /// Optional shared teardown status populated if [`Drop`] cannot confirm clean device release.
    pub fn teardown_status(&self) -> Option<Arc<std::sync::Mutex<Option<String>>>> {
        Some(self.dev.teardown_status_handle())
    }

    /// Preserves pinned staging buffers and recipe handles without calling `synHostFree` or
    /// `synRecipeDestroy` when device teardown cannot prove streams drained cleanly.
    pub(super) fn preserve_resources_for_teardown(&mut self) {
        self.stage_io.leak_for_device_teardown();
        if let Some(v) = self.vision.as_mut() {
            v.leak_pinned_for_device_teardown();
            v.leak_recipes_for_device_teardown();
        }
        self.head.leak_for_device_teardown();
        if let Some(r) = self.head_samp.as_mut() {
            r.leak_for_device_teardown();
        }
        for (r, _) in self.step_recipes.values_mut() {
            r.leak_for_device_teardown();
        }
        for (r, _) in self.step_samp_recipes.values_mut() {
            r.leak_for_device_teardown();
        }
        for r in self.embed_recipes.values_mut() {
            r.leak_for_device_teardown();
        }
        for r in self.final_recipes.values_mut() {
            r.leak_for_device_teardown();
        }
        for r in self.app_recipes.values_mut() {
            r.leak_for_device_teardown();
        }
        if let Some(m) = self.mtp.as_mut() {
            m.leak_recipes_for_device_teardown();
        }
        if let Some(rt) = self.lanes.as_mut() {
            rt.leak_recipes_for_device_teardown();
        }
        self.dev.mark_undrained();
    }

    pub fn serve_lanes(&mut self, feed: &mut dyn crate::engine::LaneFeed) -> Result<(), String> {
        if self.lanes.is_some() {
            lanes::serve(self, feed)
        } else {
            crate::engine::serve_lanes_serially(self, feed)
        }
    }

    pub(super) fn decode_recipes(&self) -> Vec<super::DecodeRecipe> {
        use super::DecodeRecipe::*;
        let mut jobs = Vec::new();
        if self.samp_ready && self.head_samp.is_none() {
            jobs.push(InklingSampledHead);
        }
        if self.mtp.is_some() && !self.mtp_has_ctx(self.spec_rows) {
            jobs.push(InklingDraftContext(self.spec_rows));
        }
        let mut widths = vec![1, self.spec_rows.max(1)];
        widths.dedup();
        for bucket in crate::engine::graph_shared::step_buckets(self.max_chunks) {
            for &rows in &widths {
                if !self.step_recipes.contains_key(&(rows, bucket)) {
                    jobs.push(InklingStep { rows, bucket, sampled: false });
                }
                if self.samp_ready && !self.step_samp_recipes.contains_key(&(rows, bucket)) {
                    jobs.push(InklingStep { rows, bucket, sampled: true });
                }
            }
            jobs.extend(self.mtp_block_jobs(bucket));
            if let Some(rt) = &self.lanes {
                for b in 2..=rt.n {
                    for &rows in &widths {
                        let ts = vec![rows; b];
                        let keep_taps = self.mtp.is_some() && rows > 1;
                        if !rt.step_recipes.contains_key(&lanes::BatchedStepKey {
                            ts: ts.clone(),
                            nch: bucket,
                            sampled: false,
                            keep_taps,
                        }) {
                            jobs.push(Lane(ts.clone(), bucket, false));
                        }
                        if self.samp_ready
                            && !rt.step_recipes.contains_key(&lanes::BatchedStepKey {
                                ts: ts.clone(),
                                nch: bucket,
                                sampled: true,
                                keep_taps,
                            })
                        {
                            jobs.push(Lane(ts, bucket, true));
                        }
                    }
                }
            }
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
        use super::DecodeRecipe::*;
        Ok(match job {
            InklingStep { rows, bucket, sampled: true } => {
                try_build_step_graph_samp(&self.dims, self.max_ctx, *bucket, *rows, &self.samp_elf_hashes)?
            }
            InklingStep { rows, bucket, sampled: false } => {
                try_build_step_graph(&self.dims, self.max_ctx, *bucket, *rows, &self.elf_hashes)?
            }
            Lane(ts, bucket, sampled) => {
                let hashes = if *sampled {
                    &self.samp_elf_hashes
                } else {
                    &self.elf_hashes
                };
                let keep_taps =
                    self.mtp.is_some() && ts.first().copied().unwrap_or(1) > 1;
                let cap = self
                    .lanes
                    .as_ref()
                    .and_then(|rt| self.dims.routed.then_some(rt.plan.routed_plan_cap));
                lanes::try_build_batched_step_graph_with_cap(
                    &self.dims,
                    self.max_ctx,
                    *bucket,
                    ts,
                    hashes,
                    *sampled,
                    keep_taps,
                    cap,
                )?
            }
            InklingDraft(bucket, sampled) => self.mtp_block_graph(*bucket, *sampled),
            InklingDraftContext(rows) => self.mtp_ctx_graph(*rows),
            InklingSampledHead => build_head_graph_samp(&self.dims, &self.samp_elf_hashes),
            _ => return Err("invalid Inkling 2 decode recipe key".into()),
        })
    }

    fn compile(&self, gb: &GraphBuilder, what: &str) -> Result<CompiledRecipe, String> {
        graph_shared::compile_bound(gb, &self.dev, &self.cache, &self.driver_version, self.verbose, what)
    }

    /// Pre-validates the one binding list of a decode-step recipe.
    fn prepare_step(&self, r: &CompiledRecipe) -> Result<PreparedLaunch, String> {
        self.prepare_step_parity(r, 0)
    }

    /// Parity `p` of a step recipe: parity 1 reads its token from the buffer parity 0 wrote
    /// its token to (and the second cursor), so it can be enqueued before that token is read.
    fn prepare_step_parity(
        &self,
        r: &CompiledRecipe,
        parity: usize,
    ) -> Result<PreparedLaunch, String> {
        self.prepare_step_slot(r, parity, |_| {})
    }

    /// [`Self::prepare_step_parity`] with `bind` applied to the pool last (the step taps bind
    /// their slot's buffers).
    fn prepare_step_slot(
        &self,
        r: &CompiledRecipe,
        parity: usize,
        bind: impl FnOnce(&mut BTreeMap<String, u64>),
    ) -> Result<PreparedLaunch, String> {
        let mut pool = BTreeMap::new();
        for (k, &v) in &self.weights_addr {
            pool.insert(k.clone(), v);
        }
        for (k, &(v, _)) in &self.kv_addr {
            pool.insert(k.clone(), v);
        }
        for (k, &(v, _)) in &self.step_act_addr {
            pool.insert(k.clone(), v);
        }
        if parity == 1 {
            let ids = self.step_act_addr.get("ids").ok_or("missing step 'ids'")?.0;
            let tokens = self
                .step_act_addr
                .get("tokens")
                .ok_or("missing step 'tokens'")?
                .0;
            let cursor_b = self
                .step_act_addr
                .get("cursor_b")
                .ok_or("missing step 'cursor_b'")?
                .0;
            pool.insert("ids".into(), tokens);
            pool.insert("tokens".into(), ids);
            pool.insert("cursor".into(), cursor_b);
        }
        bind(&mut pool);
        let exact = select_exact_bindings(r, &pool)?;
        r.prepare_launch(&exact)
            .map_err(|e| format!("prepare decode step launch: {e}"))
    }

    fn ensure_step(&mut self, rows: u64, bucket: u64) -> Result<(), String> {
        self.ensure_step_mode(rows, bucket, false)
    }

    fn ensure_step_mode(&mut self, rows: u64, bucket: u64, sampled: bool) -> Result<(), String> {
        if sampled && self.samp_ready {
            if self.step_samp_recipes.contains_key(&(rows, bucket)) {
                return Ok(());
            }
            let gb = self.describe_decode_recipe(&super::DecodeRecipe::InklingStep { rows, bucket, sampled: true })?;
            let r = self.compile(
                &gb,
                &format!("sampled decode step ({rows} rows, {bucket} chunks)"),
            )?;
            let prepared = self.prepare_step(&r)?;
            if rows == 1 {
                let ahead = [
                    self.prepare_step_parity(&r, 0)?,
                    self.prepare_step_parity(&r, 1)?,
                ];
                self.step_samp_fb.insert((rows, bucket), ahead);
            }
            self.step_samp_recipes.insert((rows, bucket), (r, prepared));
            return Ok(());
        }
        if self.step_recipes.contains_key(&(rows, bucket)) {
            return Ok(());
        }
        let gb = self.describe_decode_recipe(&super::DecodeRecipe::InklingStep { rows, bucket, sampled: false })?;
        let r = self.compile(&gb, &format!("decode step ({rows} rows, {bucket} chunks)"))?;
        let prepared = self.prepare_step(&r)?;
        if rows == 1 {
            let ahead = [
                self.prepare_step_parity(&r, 0)?,
                self.prepare_step_parity(&r, 1)?,
            ];
            self.step_fb.insert((rows, bucket), ahead);
        }
        self.step_recipes.insert((rows, bucket), (r, prepared));
        Ok(())
    }

    /// Builds the enqueue-ahead bindings of a one-row bucket (greedy or on-card sampled).
    fn ensure_step_fb_mode(&mut self, bucket: u64, sampled: bool) -> Result<(), String> {
        if sampled {
            if self.step_samp_fb.contains_key(&(1, bucket)) {
                return Ok(());
            }
            self.ensure_step_mode(1, bucket, true)?;
            if !self.step_samp_fb.contains_key(&(1, bucket)) {
                let ahead = [
                    self.prepare_step_parity(&self.step_samp_recipes[&(1, bucket)].0, 0)?,
                    self.prepare_step_parity(&self.step_samp_recipes[&(1, bucket)].0, 1)?,
                ];
                self.step_samp_fb.insert((1, bucket), ahead);
            }
            return Ok(());
        }
        if self.step_fb.contains_key(&(1, bucket)) {
            return Ok(());
        }
        self.ensure_step_mode(1, bucket, false)?;
        if !self.step_fb.contains_key(&(1, bucket)) {
            let ahead = [
                self.prepare_step_parity(&self.step_recipes[&(1, bucket)].0, 0)?,
                self.prepare_step_parity(&self.step_recipes[&(1, bucket)].0, 1)?,
            ];
            self.step_fb.insert((1, bucket), ahead);
        }
        Ok(())
    }

    /// Enqueue-ahead `K = 0` decode (greedy, or sampled with the on-card sampler): the next step
    /// is queued while the current one runs and reads its token on the card (parity bindings).
    /// Whether a request may take this loop, and when one more step may be queued, is
    /// `verified/step_ahead.bend` — the same laws the Qwen and Gemma loops use. Sampled requests
    /// wait for `step_k0_hold` tokens (`--k0-hold`) before queuing a second step so short answers
    /// end without draining an extra step. A step queued behind the one that ends the answer runs
    /// to its end and its token is dropped; its row is still written, so prefix-reuse accounting
    /// (`reuse.will_write`) happens at launch, not at collection.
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
        let ids = self.step_act_addr["ids"].0;
        let tokens = self.step_act_addr["tokens"].0;
        let cursor = self.step_act_addr["cursor"].0;
        let cursor_b = self.step_act_addr["cursor_b"].0;
        let tok_out = [tokens, ids];
        let cur = [cursor, cursor_b];
        let hold = if sampled { self.step_k0_hold } else { 0 };
        // a bucket compiled on first use is not decode time
        self.ensure_step_fb_mode(
            step_bucket(
                (prompt_len as u64 + 1).div_ceil(IK_CHUNK),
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
        // (parity, bucket, the taps' launch, cursor) of each queued step, oldest first
        let mut flights: std::collections::VecDeque<(usize, u64, Option<insight_rt::Launch>, u64)> =
            std::collections::VecDeque::new();
        let res = (|| -> Result<(), String> {
            loop {
                while crate::verified::step_ahead_may_launch(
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
                    let bucket = step_bucket((cursor_val + 1).div_ceil(IK_CHUNK), self.max_chunks);
                    // a bucket compiled on first use is not decode time (as in the plain loop)
                    let t_rec = Instant::now();
                    self.ensure_step_fb_mode(bucket, sampled)?;
                    compile_ms += t_rec.elapsed().as_secs_f64() * 1000.0;
                    if launched > 0 {
                        // the last step that read this cursor (two launches back) is collected
                        self.write_i32_scalar(cur[p], cursor_val as i32)?;
                    }
                    // reuse: every launched row is written, collected or not
                    self.reuse.will_write(cursor_val + 1);
                    // step taps: the launch is counted before it is submitted
                    let pick = self.step_pick(1, bucket, sampled, Some(p))?;
                    let tl = insight_rt::last(self);
                    let (recipe, prep) = self.step_launch(pick);
                    let (d, lmax) = (&self.dims, self.max_ctx);
                    self.live
                        .launch_begin_with(readout::step_key(1, bucket, None), || {
                            readout::verify(d, lmax, 1, bucket)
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
                    flights.push_back((p, bucket, tl, cursor_val));
                    p ^= 1;
                    launched += 1;
                }
                let Some((fp, _bucket, tl, cursor_val)) = flights.pop_front() else {
                    break;
                };
                if cancel {
                    flights.push_front((fp, _bucket, tl, cursor_val));
                    break;
                }
                events[fp]
                    .synchronize()
                    .map_err(|e| format!("wait decode step {steps}: {e}"))?;
                let tok = self.read_i32_scalar(tok_out[fp])?;
                // the step read the token before it (the first one, or the last step's)
                let tok_in = generated.last().copied().unwrap_or(first_tok);
                insight_rt::step(self, insight_rt::Path::K0, tl, 1, cursor_val, &[tok_in], &[tok])?;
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

    fn ensure_head_samp(&mut self) -> Result<f64, String> {
        if self.head_samp.is_some() {
            return Ok(0.0);
        }
        let t0 = Instant::now();
        let gb = self.describe_decode_recipe(&super::DecodeRecipe::InklingSampledHead)?;
        let r = self.compile(&gb, "sampled head")?;
        self.head_samp = Some(r);
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    fn ensure_embed(&mut self, t: u64) -> Result<(), String> {
        if !self.embed_recipes.contains_key(&t) {
            let gb = build_embed_graph(&self.dims, t, &self.elf_hashes);
            let r = self.compile(&gb, &format!("embed T={t}"))?;
            self.embed_recipes.insert(t, r);
        }
        Ok(())
    }

    fn ensure_final(&mut self, t: u64) -> Result<(), String> {
        if !self.final_recipes.contains_key(&t) {
            let gb = build_final_graph(&self.dims, t, &self.elf_hashes);
            let r = self.compile(&gb, &format!("final mix T={t}"))?;
            self.final_recipes.insert(t, r);
        }
        Ok(())
    }

    fn ensure_app(&mut self, kind: IkKind, t: u64, nch: u64) -> Result<(), String> {
        let key = (kind, t, if kind.sliding { 0 } else { nch });
        if !self.app_recipes.contains_key(&key) {
            let gb = try_build_app_graph(&self.dims, kind, t, self.max_ctx, nch, &self.elf_hashes)?;
            let r = self.compile(&gb, &format!("prefill application {} T={t} C={nch}", kind.tag()))?;
            self.app_recipes.insert(key, r);
        }
        Ok(())
    }

    /// The row buffer that holds source `s` of the wiring during a prefill tile.
    fn src_buf(&self, s: usize) -> u64 {
        self.pf_buf[self.buf_of_src[s]]
    }

    /// Launches application `a` of a prefill tile of `t` rows (`nch`: chunks a global layer reads).
    fn launch_prefill_app(&mut self, a: usize, t: u64, nch: u64) -> Result<(), String> {
        let app = self.dims.apps[a];
        let kind = IkKind {
            sliding: app.sliding,
            msgs: app.msgs,
            expert_fmt: self.dims.routed.then(|| self.dims.layer_fmt[app.layer]),
        };
        let nkey = if kind.sliding { 0 } else { nch };
        let fresh = !matches!(&self.pf_prepared[a], Some((pt, pn, _)) if *pt == t && *pn == nkey);
        if fresh {
            let recipe = &self.app_recipes[&(kind, t, nkey)];
            let w = &self.dims.wires[a];
            let mut pool = self.pf_scratch.clone();
            pool.insert("x_in".into(), self.src_buf(w.x_in));
            pool.insert("A_out".into(), self.src_buf(a + 1));
            pool.insert("cursor".into(), self.pf_cursor);
            pool.insert("tau".into(), self.weights_addr["tau"]);
            for i in 0..IK_MAX_STATES as usize {
                let addr = match w.attn_states.get(i) {
                    Some(&s) => self.src_buf(s),
                    None => self.pf_dummy[i],
                };
                pool.insert(format!("S{i}"), addr);
            }
            if kind.msgs {
                for i in 0..IK_MAX_STATES as usize {
                    let addr = match w.msg_states.get(i) {
                        Some(&s) => self.src_buf(s),
                        None => self.pf_dummy[IK_MAX_STATES as usize + i],
                    };
                    pool.insert(format!("P{i}"), addr);
                }
                let prev = w
                    .msg_prev
                    .ok_or_else(|| format!("application {a} has messages but no previous pass"))?;
                pool.insert("ph".into(), self.src_buf(prev));
                pool.insert("ctl_msg".into(), self.weights_addr["ctl_msg"]);
            }
            // the layer's weights and the application's state and control words, under their
            // generic names
            let lp = format!("L{}_", app.layer);
            for (name, &addr) in self
                .weights_addr
                .range(lp.clone()..)
                .take_while(|(name, _)| name.starts_with(&lp))
            {
                pool.insert(format!("L_{}", &name[lp.len()..]), addr);
            }
            if let Some(&addr) = self.weights_addr.get("ik_nvfp4_lut") {
                pool.insert("ik_nvfp4_lut".into(), addr);
            }
            let ap = format!("A{a}_");
            for (name, &addr) in self
                .weights_addr
                .range(ap.clone()..)
                .take_while(|(name, _)| name.starts_with(&ap))
            {
                pool.insert(format!("A_{}", &name[ap.len()..]), addr);
            }
            for (name, &(addr, _)) in self
                .kv_addr
                .range(ap.clone()..)
                .take_while(|(name, _)| name.starts_with(&ap))
            {
                pool.insert(format!("A_{}", &name[ap.len()..]), addr);
            }
            let exact = select_exact_bindings(recipe, &pool)?;
            let prepared = recipe
                .prepare_launch(&exact)
                .map_err(|e| format!("prepare prefill application {a} T={t}: {e}"))?;
            self.pf_prepared[a] = Some((t, nkey, prepared));
        }
        let recipe = &self.app_recipes[&(kind, t, nkey)];
        let prepared = &self.pf_prepared[a].as_ref().expect("prepared above").2;
        recipe
            .launch_prepared(&self.dev, prepared)
            .map_err(|e| format!("launch prefill application {a} T={t} C={nch}: {e}"))
    }

    /// Before launch `st.launches` of the prefill tile loop: the trace windows of
    /// `--profile-steps pA-B` open and close here.
    fn prof_before(&mut self, st: &mut IkPrefill) -> Result<(), String> {
        if let Some(p) = self.prof.as_mut() {
            p.before_launch(&self.dev, st.launches, true)?;
        }
        st.launches += 1;
        Ok(())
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

    /// Samples from a logits row on the card: the row is read back, the soft cap is applied in
    /// f32 as the reference does, and the host sampler draws from the rows the model can emit.
    fn sample_from_logits(
        &mut self,
        logits_hbm: u64,
        params: &GenParams,
        seq_pos: u32,
    ) -> Result<i32, String> {
        self.sample_logits_row(logits_hbm, 0, params, seq_pos)
    }

    fn dev_sample_params(&self, params: &GenParams) -> crate::sampler::DevSampleParams {
        SampleParams {
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            min_p: params.min_p,
            seed: params.seed,
            coupled: params.coupled,
            draft_trunc: params.draft_trunc,
        }
        .to_dev(self.dims.vocab_out)
    }

    /// Uploads sampler parameters and starting sequence position (`prompt_len - 1`) once per
    /// sampled request before prefill starts.
    fn begin_samp_request(&mut self, params: &GenParams, prompt_len: usize) -> Result<(), String> {
        let d = self.dev_sample_params(params);
        let (af, ai, ap) = (
            self.step_act_addr[crate::engine::sampler::SAMP_F].0,
            self.step_act_addr[crate::engine::sampler::SAMP_I].0,
            self.step_act_addr[crate::engine::sampler::SAMP_POS0].0,
        );
        graph_shared::upload_sampler_params(&self.dev, &mut self.stage_io, &d, [af, ai, ap], prompt_len)
    }

    /// [`Self::sample_from_logits`] for row `row` of a logits tensor of several rows (fallback
    /// when on-card sampling is unavailable).
    fn sample_logits_row(
        &mut self,
        logits_hbm: u64,
        row: usize,
        params: &GenParams,
        seq_pos: u32,
    ) -> Result<i32, String> {
        let bf16 = self.read_logits_row(logits_hbm, row, seq_pos)?;
        let dev_sp = self.dev_sample_params(params);
        Ok(sample_row(&bf16, &dev_sp, 0, seq_pos, true).token as i32)
    }

    /// Row `row` of the logits tensor at `logits_hbm` (input position `seq_pos`), read back over
    /// the tokens the model can emit, with the soft cap applied as the reference does.
    fn read_logits_row(&mut self, logits_hbm: u64, row: usize, seq_pos: u32) -> Result<Vec<u16>, String> {
        let vocab = self.dims.vocab_out as usize;
        let bytes = vocab * 2;
        let logits_hbm = logits_hbm + (row as u64) * self.dims.vocab_pad * 2;
        self.dev
            .copy_d2h_pinned_sync(logits_hbm, &mut self.stage_io, bytes)
            .map_err(|e| format!("read logits D2H: {e}"))?;
        let raw = &self.stage_io.as_slice()[..bytes];
        let cap = self.dims.logit_softcap;
        let mut bf16: Vec<u16> = raw.as_chunks::<2>().0.iter().map(|&ch| u16::from_le_bytes(ch)).collect();
        // `--circuit-breaker`: a NaN or an infinity in a row the host read ends the request (the
        // row as the card wrote it: the soft cap below would turn an infinity into the cap)
        if let Some(crate::circuit_breaker::Verdict::End(msg)) =
            self.breaker.as_ref().map(|b| b.logits(&bf16, u64::from(seq_pos)))
        {
            return Err(msg);
        }
        graph_shared::softcap_bf16(&mut bf16, cap);
        Ok(bf16)
    }

    /// Writes every tensor of the one-row decode step (as the last launch left it) to `dir`.
    fn dump_step(&mut self, dir: &std::path::Path) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let cap = self.stage_io.as_slice().len();
        // the activations, and the head of every K / V state and history ring
        let list: Vec<(String, u64, u64)> = self
            .step_act_addr
            .iter()
            .map(|(n, &(a, b))| (n.clone(), a, b))
            .chain(
                self.kv_addr
                    .iter()
                    .map(|(n, &(a, b))| (n.clone(), a, b.min(64 << 20))),
            )
            .collect();
        for (name, addr, bytes) in list {
            let mut out = Vec::with_capacity(bytes as usize);
            let mut off = 0u64;
            while off < bytes {
                let n = ((bytes - off) as usize).min(cap);
                self.dev
                    .copy_d2h_pinned_sync(addr + off, &mut self.stage_io, n)
                    .map_err(|e| format!("dump '{name}': {e}"))?;
                out.extend_from_slice(&self.stage_io.as_slice()[..n]);
                off += n as u64;
            }
            std::fs::write(dir.join(format!("{name}.bin")), &out)
                .map_err(|e| format!("write dump '{name}': {e}"))?;
        }
        Ok(())
    }

    /// Runs one pass of the decode step over `toks` at positions `cursor ..` (the recipe of
    /// `toks.len()` rows must be compiled) and returns each row's arg-max token. `mark`: the
    /// pass is the live record's launch (readout: a drafter's step marks its group itself).
    fn run_rows(
        &mut self,
        toks: &[i32],
        cursor: u64,
        bucket: u64,
        mark: bool,
        sampled: bool,
    ) -> Result<Vec<i32>, String> {
        let rows = toks.len();
        // reuse: every row of the pass is written, accepted or not
        self.reuse.will_write(cursor + rows as u64);
        let (ids, cur, tokens) = (
            self.step_act_addr["ids"].0,
            self.step_act_addr["cursor"].0,
            self.step_act_addr["tokens"].0,
        );
        let buf = self.stage_io.as_mut_slice();
        for (k, &t) in toks.iter().enumerate() {
            buf[k * 4..k * 4 + 4].copy_from_slice(&t.to_le_bytes());
        }
        let coff = (rows * 4).next_multiple_of(64);
        buf[coff..coff + 4].copy_from_slice(&(cursor as i32).to_le_bytes());
        self.dev
            .copy_h2d_pinned_batch_sync(&self.stage_io, &[(0, rows * 4, ids), (coff, 4, cur)])
            .map_err(|e| format!("write step inputs H2D: {e}"))?;
        // step taps: the launch is counted before it is submitted (the caller reports the step)
        let pick = self.step_pick(rows as u64, bucket, sampled, None)?;
        if mark {
            // readout: the byte model of this pass (built once per recipe shape)
            let (d, lmax, r) = (&self.dims, self.max_ctx, rows as u64);
            self.live
                .launch_begin_with(readout::step_key(r, bucket, None), || {
                    readout::verify(d, lmax, r, bucket)
                });
        }
        let (recipe, prepared) = self.step_launch(pick);
        recipe
            .launch_prepared(&self.dev, prepared)
            .map_err(|e| format!("launch decode step (cursor={cursor}, {rows} rows): {e}"))?;
        if mark {
            self.live.launch_submitted();
        }
        self.sync_compute("decode step")?;
        self.dev
            .copy_d2h_pinned_sync(tokens, &mut self.stage_io, rows * 4)
            .map_err(|e| format!("read step tokens D2H: {e}"))?;
        Ok(self.stage_io.as_slice()[..rows * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect())
    }

    /// Runs one decode step for `tok` at position `cursor` and returns the next token.
    fn run_step(
        &mut self,
        tok: i32,
        cursor: u64,
        bucket: u64,
        params: &GenParams,
    ) -> Result<i32, String> {
        // (a host-picked request takes the card's argmax here and picks again on the host)
        let sampled_card = params.temperature > 0.0 && self.samp_ready && !params.host_picked();
        let tok = self.run_rows(&[tok], cursor, bucket, true, sampled_card)?[0];
        // after a circuit breaker's nudge the host samples the row, hotter (not with the card's
        // sampler, whose parameters are on the card)
        let nudges = self.breaker.as_ref().map_or(0, |b| b.nudges());
        if nudges > 0 && !sampled_card {
            let mut p = params.clone();
            p.temperature = crate::circuit_breaker::nudged(p.temperature, 1.0, nudges).0;
            let logits = self.step_act_addr["logits"].0;
            return self.sample_from_logits(logits, &p, cursor as u32);
        }
        if params.temperature > 0.0 && !self.samp_ready && !params.host_picked() {
            let logits = self.step_act_addr["logits"].0;
            self.sample_from_logits(logits, params, cursor as u32)
        } else {
            if sampled_card && params.sample_check {
                self.sample_check(self.step_act_addr["logits"].0, params, cursor as u32, tok)?;
            }
            Ok(tok)
        }
    }

    /// `--sample-check`: samples the raw logits row at `logits_hbm` on the host with the card's
    /// parameters and counts whether the card's pick `card_tok` differs.
    fn sample_check(&mut self, logits_hbm: u64, params: &GenParams, seq_pos: u32, card_tok: i32) -> Result<(), String> {
        let host = self.sample_from_logits(logits_hbm, params, seq_pos)?;
        self.samp_check_rows += 1;
        if host != card_tok {
            self.samp_check_bad += 1;
        }
        Ok(())
    }

    /// Logprobs: `token`'s entry from the row at `logits_hbm` (synchronised), soft-capped as the
    /// host sampler caps it, to the request's tap (nothing when it does not ask).
    fn push_logprob(&mut self, logits_hbm: u64, params: &GenParams, token: i32) -> Result<(), String> {
        let sp = self.dev_sample_params(params);
        graph_shared::push_synced_logprob(
            &self.dev,
            &mut self.stage_io,
            params.logprobs.as_ref(),
            logits_hbm,
            self.dims.vocab_out,
            self.dims.logit_softcap,
            &sp,
            token,
        )
    }

    /// Reads back the raw logits of the first `rows` rows of the last step pass.
    fn read_step_logits(&mut self, rows: usize) -> Result<Vec<u8>, String> {
        let row_bytes = self.dims.vocab_pad as usize * 2;
        let addr = self.step_act_addr["logits"].0;
        let cap = self.stage_io.as_slice().len() / row_bytes * row_bytes;
        let total = rows * row_bytes;
        let mut out = Vec::with_capacity(total);
        while out.len() < total {
            let n = (total - out.len()).min(cap);
            self.dev
                .copy_d2h_pinned_sync(addr + out.len() as u64, &mut self.stage_io, n)
                .map_err(|e| format!("read logits D2H: {e}"))?;
            out.extend_from_slice(&self.stage_io.as_slice()[..n]);
        }
        Ok(out)
    }

    /// Debug check behind `GAUDIUM_IK_VERIFY_CHECK`: runs the tokens of a finished greedy request
    /// again in passes of `rows` rows and compares every row's logits with the one-row step's.
    fn verify_check_run(
        &mut self,
        prompt_len: usize,
        generated: &[i32],
        step_logits: &[Vec<u8>],
    ) -> Result<(), String> {
        let rows = self.verify_check as usize;
        let row_bytes = self.dims.vocab_pad as usize * 2;
        let (mut passes, mut bad_tokens, mut bad_rows, mut bad_values) = (0u64, 0u64, 0u64, 0u64);
        let mut pass_ms = 0.0f64;
        let mut b = 0usize;
        // step i reads generated[i] at position prompt_len + i and gives generated[i + 1]
        while b + rows < generated.len() && b + rows <= step_logits.len() {
            let cursor = (prompt_len + b) as u64;
            let bucket = step_bucket((cursor + rows as u64).div_ceil(IK_CHUNK), self.max_chunks);
            self.ensure_step(rows as u64, bucket)?;
            let t0 = Instant::now();
            let got = self.run_rows(&generated[b..b + rows], cursor, bucket, false, false)?;
            insight_rt::stray(self);
            pass_ms += t0.elapsed().as_secs_f64() * 1000.0;
            let logits = self.read_step_logits(rows)?;
            for k in 0..rows {
                if got[k] != generated[b + k + 1] {
                    bad_tokens += 1;
                }
                let a = &logits[k * row_bytes..(k + 1) * row_bytes];
                let diff = a
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(step_logits[b + k].as_chunks::<2>().0)
                    .filter(|(x, y)| x != y)
                    .count() as u64;
                if diff > 0 {
                    bad_rows += 1;
                    bad_values += diff;
                }
            }
            passes += 1;
            b += rows;
        }
        eprintln!(
            "[gaudium] VERIFY-CHECK rows={rows}: {passes} passes ({:.2} ms per pass), {} rows; tokens differing from the one-row stream: {bad_tokens}; rows with any differing logit: {bad_rows} ({bad_values} values)",
            pass_ms / (passes.max(1) as f64),
            passes * rows as u64
        );
        Ok(())
    }

    /// Speculative decode after the first token: each launch verifies the last token and its
    /// drafts in one pass of `spec_rows` rows and emits the tokens the pass itself gives up to and
    /// including the first one a draft missed. Every emitted token is the pass's own arg-max (or
    /// its own sample at that position), and a pass of several rows gives each row the logits a
    /// one-row step gives it, so the stream is the `K = 0` stream.
    #[allow(clippy::too_many_arguments)]
    fn decode_spec(
        &mut self,
        prompt_len: usize,
        params: &GenParams,
        budget: &mut SequenceBudget,
        is_eos: &impl Fn(i32) -> bool,
        is_cancelled: &impl Fn() -> bool,
        on_token: &mut impl FnMut(i32),
        generated: &mut Vec<i32>,
    ) -> Result<SpecOutcome, String> {
        let rows = self.spec_rows as usize;
        let k = rows - 1;
        // [step] this engine verifies one width: a request may pin only that one
        crate::engine::option_support::pinned_widths(&[k as u64], params)?;
        let req = self.requests;
        let use_mtp = self.mtp.is_some();
        let oracle = match self.draft.as_ref().map(|s| &s.method) {
            Some(SpecMethod::Oracle { requests }) => requests.get(req).cloned().unwrap_or_default(),
            _ if use_mtp => Default::default(),
            _ => return Err("Inkling 2: no drafter for this request".into()),
        };
        if use_mtp {
            self.mtp_begin_request();
        }
        let logits = self.step_act_addr["logits"].0;
        let mut out = SpecOutcome::default();
        let mut bucket = 0u64;
        let t0 = Instant::now();
        let mut compile_ms = 0.0f64;
        let sampled_card = params.temperature > 0.0 && self.samp_ready;
        while budget.remaining() > 0 {
            if is_cancelled() {
                out.stopped_by_cancel = true;
                break;
            }
            // the last emitted token is generated[gi]; it sits at position prompt_len + gi
            let gi = generated.len() - 1;
            let cursor = (prompt_len + gi) as u64;
            let room = (self.max_ctx - cursor) as usize;
            if room < rows {
                // the pass would write past the context: finish with one-row steps
                // (reuse: a drafter gets no context for their rows)
                if use_mtp {
                    self.reuse.hold_before(cursor as usize);
                }
                let b1 = step_bucket((cursor + 1).div_ceil(IK_CHUNK), self.max_chunks);
                self.ensure_step_mode(1, b1, sampled_card)?;
                let tok = self.run_step(generated[gi], cursor, b1, params)?;
                let tl = insight_rt::last(self);
                insight_rt::step(self, insight_rt::Path::K0, tl, 1, cursor, &[generated[gi]], &[tok])?;
                out.launches += 1;
                budget.record_emitted(1);
                generated.push(tok);
                self.live.step(1, 0, 0);
                on_token(tok);
                if params.stop_on_eos && is_eos(tok) {
                    out.stopped_by_eos = true;
                    break;
                }
                continue;
            }
            let mut toks = vec![generated[gi]];
            let need = step_bucket((cursor + rows as u64).div_ceil(IK_CHUNK), self.max_chunks);
            if use_mtp {
                // drafts of the block drafter anchored on the last emitted token (a recipe
                // compiled on first use is not decode time)
                compile_ms += self.mtp_prepare_block(cursor, params.temperature > 0.0)?;
                // readout: every recipe of the step (the verify pass of this bucket, the
                // drafter's context pass) is ready before its launch group is timed, so a
                // first-use compile is never counted as device time
                let tc = Instant::now();
                if need != bucket {
                    self.ensure_step_mode(rows as u64, need, sampled_card)?;
                    bucket = need;
                }
                self.mtp_ensure_ctx(rows as u64, true)?;
                compile_ms += tc.elapsed().as_secs_f64() * 1000.0;
                // readout: one step is the drafter's block, the verify pass and the drafter's
                // context pass; the group is marked from the block's launch on
                // the verify's bucket: `bucket`, made ready above
                let vb = bucket;
                let db = self.mtp_bucket(cursor);
                let (d, lmax, r, g) = (&self.dims, self.max_ctx, rows as u64, &self.mtp_ref().g);
                self.live
                    .launch_begin_with(readout::step_key(r, vb, Some(db)), || {
                        readout::spec_step(d, lmax, r, vb, Some((g, db)))
                    });
                let t_d = Instant::now();
                let d = self.mtp_draft(generated[gi], cursor, params.temperature > 0.0)?;
                self.mtp_mut().stats.draft_ms += t_d.elapsed().as_secs_f64() * 1000.0;
                // the drafts a block yields for this verify are the verified count
                // (`mtp_draft_count`); the block returns one draft for each of its mask rows
                let n = self.mtp_ref().g.drafts(k as u64) as usize;
                let drafts = d.get(..n).ok_or_else(|| {
                    format!("Inkling 2: the drafter block gave {} drafts, {n} expected", d.len())
                })?;
                toks.extend_from_slice(drafts);
            } else {
                // drafts of the host oracle: the known continuation, with the marked ones made wrong
                for j in 0..k {
                    let Some(&t) = oracle.stream.get(gi + 1 + j) else { break };
                    let wrong = oracle.corrupt.contains(&(gi + 1 + j));
                    toks.push(if wrong { (t + 1) % self.dims.vocab_out as i32 } else { t });
                }
            }
            let n_drafts = toks.len() - 1;
            toks.resize(rows, 0);
            if need != bucket {
                let tc = Instant::now();
                self.ensure_step_mode(rows as u64, need, sampled_card)?;
                compile_ms += tc.elapsed().as_secs_f64() * 1000.0;
                bucket = need;
            }
            let t_v = Instant::now();
            let mut got = self.run_rows(&toks, cursor, bucket, !use_mtp, sampled_card)?;
            let tl = insight_rt::last(self);
            if params.temperature > 0.0 && !sampled_card {
                // host-sampler fallback when on-card sampler kernels are absent
                for r in 0..=n_drafts {
                    got[r] = self.sample_logits_row(logits, r, params, (cursor + r as u64) as u32)?;
                    if r == n_drafts || got[r] != toks[r + 1] {
                        break;
                    }
                }
            }
            let accepted = chain_accept(&toks[..=n_drafts], &got[..=n_drafts]);
            if use_mtp {
                // the drafter's context of the verify's rows, queued behind it (the rows past the
                // accepted ones sit at or beyond the next anchor: never read, written again when
                // those positions are committed); the next block's recurrent context is the row
                // of the last accepted token
                self.mtp_mut().stats.verify_ms += t_v.elapsed().as_secs_f64() * 1000.0;
                let t_c = Instant::now();
                compile_ms += self.mtp_ctx(rows as u64, true)?;
                self.mtp_mut().stats.ctx_ms += t_c.elapsed().as_secs_f64() * 1000.0;
                self.mtp_set_frnn(accepted as u64, rows as u64);
                self.mtp_record(n_drafts, accepted);
            }
            out.launches += 1;
            out.drafted += n_drafts as u64;
            out.accepted += accepted as u64;
            let mut emitted = 0u64;
            for &tok in &got[..=accepted] {
                if budget.remaining() == 0 {
                    break;
                }
                budget.record_emitted(1);
                generated.push(tok);
                on_token(tok);
                emitted += 1;
                if params.stop_on_eos && is_eos(tok) {
                    out.stopped_by_eos = true;
                    break;
                }
            }
            // step taps: the verify step's emitted rows (each read the token before it)
            let e = emitted as usize;
            insight_rt::step(self, insight_rt::Path::Verify, tl, rows as u64, cursor, &toks[..e], &got[..e])?;
            // readout: the drafter's context pass was queued behind the verify; the step's tokens
            // are out, so it is synchronised before the step closes (its bytes are charged to this
            // step, and its time with them)
            if use_mtp {
                self.sync_compute("drafter context")?;
                if self.mtp_ref().calib.is_some() {
                    self.mtp_calibrate_ctx(rows as u64)?;
                }
            }
            self.live.step(emitted, n_drafts as u64, accepted as u64);
            if out.stopped_by_eos {
                break;
            }
        }
        out.decode_ms = (t0.elapsed().as_secs_f64() * 1000.0 - compile_ms).max(0.0);
        if use_mtp {
            self.mtp_calibrate_store()?;
        }
        if use_mtp && self.verbose {
            eprintln!("[gaudium] inkling2 drafter: {}", self.mtp_summary());
        }
        Ok(out)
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
                "Inkling2 engine is poisoned after a failed stream drain; reload the model".into(),
            );
        }
        self.samp_check_rows = 0;
        self.samp_check_bad = 0;
        lanes::activate(self, 0);
        // vision: the request's images (taken even when the request fails) against its
        // placeholder rows
        if let Some(v) = self.vision.as_mut() {
            v.begin_request(prompt_ids, self.step_prefill)?;
        }
        if prompt_ids.is_empty() {
            return Err("prompt must contain at least 1 token".into());
        }
        // penalties, logit_bias and a grammar: the host picks each token from the row it reads
        // back (`engine::host_pick::Picker`, as the Qwen4 paths), at K=0 (`run_generate_inner`)
        if let Some(&bad) = prompt_ids
            .iter()
            .find(|&&id| id < 0 || (id as u64) >= self.dims.vocab_in)
        {
            return Err(format!(
                "prompt token id {bad} is outside the vocabulary (0..{})",
                self.dims.vocab_in
            ));
        }
        crate::engine::teacher_force::check_forced_tokens(
            params.force_tokens.as_deref(),
            self.dims.vocab_out,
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
            cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                || breaker.as_ref().is_some_and(|b| b.ended())
        };
        let mut watched = |tok: i32| match &breaker {
            Some(b) if b.ended() => {}
            Some(b) if matches!(b.token(tok), crate::circuit_breaker::Verdict::End(_)) => {}
            _ => on_token(tok),
        };
        // step taps: the request's prompt, before its prefill writes the caches (also a request
        // that asks for no readout)
        if let Err(e) =
            insight_rt::begin_request_on(self, 0, prompt_ids, params.insight.clone(), params.steer_ask(), breaker.clone())
        {
            self.breaker = None;
            return Err(e);
        }

        let method_label = self.live_method_label(params);
        self.live
            .begin_request(prompt_ids.len() as u64, &method_label, "");
        self.live.prefill_progress(0);
        let res = self.run_generate_inner(
            prompt_ids,
            params,
            &mut budget,
            &is_eos,
            &is_cancelled,
            &mut watched,
            &method_label,
        );
        self.live.end_request();
        let res = match (res, insight_rt::end_request_on(self, 0)) {
            (Ok(r), Err(e)) => Err(e).map(|()| r),
            (r, _) => r,
        };
        // a request the breaker ended fails with its reason; a failure it did not cause is
        // recorded as the guard's fault event
        let res = match (&breaker, res) {
            (Some(b), Ok(_)) if b.ended() => {
                Err(b.why().unwrap_or_else(|| "circuit breaker".into()))
            }
            (Some(b), Err(e)) if !b.ended() => {
                b.fault(&e);
                Err(e)
            }
            (_, r) => r,
        };
        self.breaker = None;
        // reuse: a drafter's last context launch may still be queued; its rows count as held
        // only once it is known to be in
        let res = res.and_then(|rep| self.sync_compute("end of request").map(|()| rep));
        if res.is_ok() && !self.dev.is_undrained() && !self.stage_io.is_empty() {
            let rep = res.as_ref().expect("checked is_ok");
            // reuse: the rows of the tokens fed during the decode are held too
            self.reuse_request_done(prompt_ids.len(), &rep.generated_tokens);
            return res;
        }
        // never leave a launch queued behind an error return, and preserve teardown resources on poison
        let drain_res = self.dev.sync_all();
        if drain_res.is_err() {
            self.dev.mark_undrained();
        }
        let drain_ok = drain_res.is_ok() && !self.dev.is_undrained() && !self.stage_io.is_empty();
        if !drain_ok {
            if let Some(rt) = self.lanes.as_mut() {
                rt.drain_failed = crate::verified::ikl_poison_next(rt.drain_failed, false);
            }
            self.preserve_resources_for_teardown();
        }
        match (res, drain_res) {
            (Err(e), Err(se)) => Err(format!("{e}; stream drain failed ({se})")),
            (Ok(_), Err(se)) => Err(format!("stream drain failed ({se})")),
            (Err(e), Ok(())) => Err(e),
            (Ok(_), Ok(())) => {
                Err("Inkling2 engine is poisoned after an unconfirmed stream drain".into())
            }
        }
    }

    /// Prefills `prompt_ids` in tiles and returns the first generated token with the time spent
    /// on first-use recipe compiles.
    fn prefill_tiles(
        &mut self,
        prompt_ids: &[i32],
        start: usize,
        params: &GenParams,
        is_cancelled: &impl Fn() -> bool,
    ) -> Result<Option<(i32, f64)>, String> {
        let mut st = self.prefill_begin(prompt_ids.len(), start);
        while st.tiles_left() > 0 {
            if is_cancelled() {
                return Ok(None);
            }
            self.prefill_run_tile(&mut st, prompt_ids)?;
        }
        if let Some(p) = self.prof.as_mut() {
            p.end_phase(&self.dev, st.launches, true)?;
        }
        let first_tok = self.prefill_readout(&mut st, prompt_ids, params)?;
        Ok(Some((first_tok, st.recipe_ms)))
    }

    /// Starts the prefill of a prompt of `prompt_len` rows whose rows before `start` are taken
    /// over (prefix reuse). Nothing is launched.
    pub(super) fn prefill_begin(&self, prompt_len: usize, start: usize) -> IkPrefill {
        IkPrefill {
            pos: start,
            tiles_left: ik_prefill_tiles(
                start as u64,
                prompt_len as u64,
                self.prefill_tile,
                self.max_ctx,
                self.max_chunks,
            ),
            last_tile: 0,
            last_valid: 0,
            recipe_ms: 0.0,
            head_due: false,
            begun: false,
            launches: 0,
        }
    }

    /// One prompt tile of `st` (the first also runs the vision tower), synchronised: only the
    /// active lane's caches carry anything to the next tile.
    pub(super) fn prefill_run_tile(&mut self, st: &mut IkPrefill, prompt_ids: &[i32]) -> Result<(), String> {
        if st.tiles_left == 0 {
            return Err("internal: inkling2 prefill tile past the prompt".into());
        }
        let n_apps = self.dims.n_apps;
        if !st.begun {
            st.begun = true;
            // vision: the tower runs first, its features land in the feature buffer
            self.ikv_run_tower()?;
            // step taps: the rows taken over hold this prompt's keys
            if st.pos > 0 {
                insight_rt::prefill_rows(self, st.pos as u64);
            }
        }
        let pos = st.pos;
        // `tv` prompt rows run as a tile of `t` rows (a ladder of sizes: the rows past the prompt
        // are computed, written past the cursor and never read; the next pass writes them again)
        let (tv, t, nch) = ik_tile_at(
            pos as u64,
            (prompt_ids.len() - pos) as u64,
            self.prefill_tile,
            self.max_ctx,
            self.max_chunks,
        );
        let end_pos = pos as u64 + t;
        self.reuse.will_write(end_pos);
        st.last_tile = t;
        st.last_valid = tv;

        let t_rec = Instant::now();
        self.ensure_embed(t)?;
        for kind in self.dims.kinds() {
            self.ensure_app(kind, t, nch)?;
        }
        st.recipe_ms += t_rec.elapsed().as_secs_f64() * 1000.0;

        let tile_bytes = (t as usize) * 4;
        self.stage_io.as_mut_slice()[..tile_bytes].fill(0);
        for (k, &id) in prompt_ids[pos..pos + tv as usize].iter().enumerate() {
            self.stage_io.as_mut_slice()[k * 4..k * 4 + 4].copy_from_slice(&id.to_le_bytes());
        }
        self.dev
            .copy_h2d_pinned_sync(&self.stage_io, tile_bytes, self.pf_ids)
            .map_err(|e| format!("upload prefill ids: {e}"))?;
        self.write_i32_scalar(self.pf_cursor, pos as i32)?;

        // embedding of the tile's rows into the buffer of source 0 (vision: image rows take
        // their features)
        self.prof_before(st)?;
        if !self.ikv_embed_tile(prompt_ids, pos, t)? {
            let mut pool = self.pf_scratch.clone();
            for name in ["embed", "w_embed"] {
                pool.insert(name.to_string(), self.weights_addr[name]);
            }
            pool.insert("ids".into(), self.pf_ids);
            pool.insert("x0".into(), self.src_buf(0));
            let r = &self.embed_recipes[&t];
            let bind = select_exact_bindings(r, &pool)?;
            r.launch_checked(&self.dev, &bind)
                .map_err(|e| format!("launch embed T={t}: {e}"))?;
        }
        for a in 0..n_apps {
            self.prof_before(st)?;
            self.launch_prefill_app(a, t, nch)?;
            if self.cal.is_some() {
                self.sync_compute("fp8 calibrate")?;
                let app = &self.dims.apps[a];
                let cal = self.cal.as_mut().expect("checked");
                fp8::calibrate_ik_app(
                    cal,
                    &self.dev,
                    &self.dims,
                    &self.pf_scratch,
                    a,
                    app.sliding,
                    app.msgs,
                    tv,
                )?;
            }
        }
        // the tile's launches beyond its applications, as the readout plans them
        // (`readout::ik_tile_runs_*`): the final mix and norm for a drafter's context pass or the
        // prompt's last row, the drafter's context of the tile's rows while its taps are in the
        // tile's buffers, and the head after the last tile
        let drafter = self.mtp.is_some();
        let last = pos + tv as usize >= prompt_ids.len();
        if readout::ik_tile_runs_final(drafter, last) {
            let t_rec = Instant::now();
            self.ensure_final(t)?;
            st.recipe_ms += t_rec.elapsed().as_secs_f64() * 1000.0;
            self.prof_before(st)?;
            self.launch_final_mix(t)?;
        }
        if readout::ik_tile_runs_ctx(drafter) {
            st.recipe_ms += self.mtp_ctx(t, false)?;
        }
        st.head_due = readout::ik_tile_runs_head(last);
        self.sync_compute("prefill tile")?;
        if self.mtp.as_ref().is_some_and(|m| m.calib.is_some()) {
            self.mtp_calibrate_ctx(tv)?;
        }
        st.pos += tv as usize;
        st.tiles_left -= 1;
        self.reuse.rows_in(st.pos);
        // step taps: the tile's key rows are in (synchronised above)
        insight_rt::prefill_rows(self, st.pos as u64);
        // readout: the tile's launches (the last one also carries the prompt's readout)
        let (d, lmax, g) = (&self.dims, self.max_ctx, self.mtp.as_ref().map(|m| &m.g));
        let last = st.tiles_left == 0;
        self.live.prefill_tile(
            st.pos as u64,
            readout::prefill_tile_launches(d, g.is_some(), last),
            readout::tile_key(t, nch, g.is_some(), last),
            || readout::prefill_tile(d, lmax, t, nch, g, last),
        );
        Ok(())
    }

    /// After the prompt's last tile, in the same slice (its final mix ran with it and left the
    /// rows in shared buffers): the readout of its last row. Returns the first generated token.
    pub(super) fn prefill_readout(
        &mut self,
        st: &mut IkPrefill,
        prompt_ids: &[i32],
        params: &GenParams,
    ) -> Result<i32, String> {
        if st.tiles_left > 0 || !st.head_due {
            return Err("internal: inkling2 prefill readout before the prompt's last tile".into());
        }
        let hid = self.dims.hid;
        let (last_tile, last_valid) = (st.last_tile, st.last_valid);
        if self.mtp.is_some() {
            // the next block's recurrent context is the prompt's last row
            self.mtp_set_frnn(last_valid - 1, last_tile);
        }
        let sampled_card = params.temperature > 0.0 && self.samp_ready && !params.host_picked();
        if sampled_card {
            st.recipe_ms += self.ensure_head_samp()?;
        }
        {
            let mut pool = self.pf_scratch.clone();
            pool.insert("h_in".into(), self.pf_hfin + ik_tile_last_row(last_valid) * hid * 2);
            pool.insert("W_head".into(), self.weights_addr["W_head"]);
            if sampled_card {
                for (name, _) in crate::engine::sampler::sampler_param_specs() {
                    pool.insert(name.to_string(), self.step_act_addr[name].0);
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
        if params.temperature > 0.0 && !sampled_card && !params.host_picked() {
            self.sample_from_logits(
                self.pf_scratch["logits"],
                params,
                (prompt_ids.len() - 1) as u32,
            )
        } else {
            let tok = self.read_i32_scalar(self.pf_scratch["tokens"])?;
            if sampled_card && params.sample_check {
                self.sample_check(self.pf_scratch["logits"], params, (prompt_ids.len() - 1) as u32, tok)?;
            }
            Ok(tok)
        }
    }

    /// Launches the final mix and norm over the prefill tile of `t` rows into `pf_hfin` (the
    /// recipe must be compiled).
    fn launch_final_mix(&mut self, t: u64) -> Result<(), String> {
        let n_apps = self.dims.n_apps;
        let fin: Vec<usize> = self.dims.fin_states().to_vec();
        let mut pool = self.pf_scratch.clone();
        pool.insert("x_in".into(), self.src_buf(n_apps));
        for i in 0..IK_MAX_STATES as usize {
            let addr = match fin.get(i) {
                Some(&s) => self.src_buf(s),
                None => self.pf_dummy[i],
            };
            pool.insert(format!("S{i}"), addr);
        }
        for name in ["ctl_fin", "q_fin", "w_final"] {
            pool.insert(name.to_string(), self.weights_addr[name]);
        }
        pool.insert("h_final".into(), self.pf_hfin);
        let r = &self.final_recipes[&t];
        let bind = select_exact_bindings(r, &pool)?;
        r.launch_checked(&self.dev, &bind)
            .map_err(|e| format!("launch final mix T={t}: {e}"))
    }

    /// Under teacher forcing, records exact soft-capped f64 NLL of `force_tokens[pos]`,
    /// logs a `ForkRecord` when `engine_tok` differs, and returns the forced token.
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
        let bytes = self.dims.vocab_out as usize * 2;
        self.dev
            .copy_d2h_pinned_sync(logits_hbm, &mut self.stage_io, bytes)
            .map_err(|e| format!("read logits D2H (teacher force): {e}"))?;
        Ok(forcing.record(pos, engine_tok, forced, &self.stage_io.as_slice()[..bytes], self.dims.logit_softcap))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_generate_inner(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        budget: &mut SequenceBudget,
        is_eos: &impl Fn(i32) -> bool,
        is_cancelled: &impl Fn() -> bool,
        on_token: &mut impl FnMut(i32),
        method: &str,
    ) -> Result<GenReport, String> {
        if let Some(p) = self.prof.as_mut() {
            p.begin_request();
        }
        let t_prefill = Instant::now();
        let mut generated = Vec::with_capacity(budget.max_new() as usize);
        let mut forcing = crate::engine::teacher_force::Forcing::default();
        let mut stopped_by_eos = false;
        let mut stopped_by_cancel = false;
        let cancelled_report = |ttft_ms: f64| GenReport {
            prompt_tokens: prompt_ids.len(),
            ttft_ms,
            stopped_by_cancel: true,
            ..GenReport::default()
        };

        let sampled_card = params.temperature > 0.0 && self.samp_ready && !params.host_picked();
        if sampled_card {
            self.begin_samp_request(params, prompt_ids.len())?;
        }

        // reuse: where the prefill starts (0: nothing is taken over)
        let (start, prefix_common) = self.reuse_begin(prompt_ids, params.cache_prompt)?;
        if start > 0 {
            self.live.set_cached(start as u64);
        }

        // ---- PREFILL ----
        let (mut first_tok, recipe_ms) = if self.step_prefill {
            // debug: the prompt one row at a time through the decode step
            let mut tok = 0i32;
            for (i, &id) in prompt_ids.iter().enumerate() {
                if is_cancelled() {
                    return Ok(cancelled_report(t_prefill.elapsed().as_secs_f64() * 1000.0));
                }
                let bucket = step_bucket((i as u64 + 1).div_ceil(IK_CHUNK), self.max_chunks);
                self.ensure_step_mode(1, bucket, sampled_card)?;
                tok = self.run_step(id, i as u64, bucket, params)?;
                self.live.prefill_progress(i as u64 + 1);
            }
            // step taps: the prompt's rows went through the decode step unreported
            insight_rt::stray(self);
            insight_rt::prefill_rows(self, prompt_ids.len() as u64);
            (tok, 0.0)
        } else {
            match self.prefill_tiles(prompt_ids, start, params, is_cancelled)? {
                Some(v) => v,
                None => return Ok(cancelled_report(t_prefill.elapsed().as_secs_f64() * 1000.0)),
            }
        };
        if let Some(dir) = self.dump_dir.clone() {
            self.dump_step(&dir)?;
        }

        let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let prefilled = prompt_ids.len() - start;
        let prefill_tok_s = (prefilled as f64) / ((ttft_ms - recipe_ms).max(1e-6) / 1000.0);
        if self.verbose {
            eprintln!(
                "[gaudium] inkling2 prefill: {} tok ({start} taken over), tiles of <= {} rows, {:.1} ms to first token of which {:.1} ms first-use recipe compile/load (excluded from the prefill rate: {:.1} tok/s)",
                prefilled,
                self.prefill_tile,
                ttft_ms,
                recipe_ms,
                prefill_tok_s
            );
        }

        // penalties, logit_bias, a grammar: the host picks every token from the row it reads
        // back, with the request's ledger, at K=0 (no drafter, no enqueue-ahead, no on-card
        // sampler)
        let mut reader = params.host_picked().then(|| {
            crate::engine::host_pick::Picker::begin(params, prompt_ids.len())
        });
        let first_logits_hbm = if self.step_prefill {
            self.step_act_addr["logits"].0
        } else {
            self.pf_scratch["logits"]
        };
        if let Some(r) = reader.as_mut() {
            let pos = (prompt_ids.len() - 1) as u32;
            let mut row = self.read_logits_row(first_logits_hbm, 0, pos)?;
            first_tok = r.pick(params, &mut row, u64::from(pos))?;
        }
        if budget.remaining() > 0 && !is_cancelled() {
            if params.force_tokens.is_some() {
                first_tok = self.apply_force(
                    params,
                    0,
                    first_tok,
                    first_logits_hbm,
                    &mut forcing,
                )?;
            }
            let first_logits_hbm = if self.step_prefill {
                self.step_act_addr["logits"].0
            } else {
                self.pf_scratch["logits"]
            };
            self.push_logprob(first_logits_hbm, params, first_tok)?;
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
        // reuse: the prompt is in (after the first token left, so the copy is not in its time)
        self.reuse_prompt_in()?;

        // ---- DECODE, speculative: an engine loaded with a drafter, unless the request asks
        // for the plain loop (the K = 0 reference of `--compare-k0`, or teacher forcing) ----
        if crate::verified::spec_request_runs_drafter(
            self.draft.is_some(),
            params.non_speculative || reader.is_some(),
        ) && params.force_tokens.is_none()
            // logprobs: read in the plain loop, which synchronises on every row
            && params.logprobs.is_none()
            // a circuit breaker with nudges keeps its requests in the plain loop
            && crate::circuit_breaker::fast_paths_kept()
            && !stopped_by_eos
            && !stopped_by_cancel
            && !generated.is_empty()
            && budget.remaining() > 0
        {
            let out = self.decode_spec(
                prompt_ids.len(),
                params,
                budget,
                is_eos,
                is_cancelled,
                on_token,
                &mut generated,
            )?;
            self.requests += 1;
            let decode_tokens = generated.len().saturating_sub(1);
            let k = self.spec_rows - 1;
            return Ok(GenReport {
                prompt_tokens: prompt_ids.len(),
                reused_tokens: start as u64,
                prefix_common: prefix_common as u64,
                generated_tokens: generated,
                ttft_ms,
                prefill_tok_s,
                decode_ms: out.decode_ms,
                decode_tok_s: decode_tokens as f64 / (out.decode_ms / 1000.0).max(1e-9),
                ms_per_step: out.decode_ms / (out.launches.max(1) as f64),
                stopped_by_eos: out.stopped_by_eos,
                stopped_by_cancel: out.stopped_by_cancel,
                launches: out.launches,
                tokens_per_launch: decode_tokens as f64 / (out.launches.max(1) as f64),
                method: format!(
                    "{} K={k} {} {}",
                    self.draft.as_ref().map_or("", |s| s.method_name()),
                    readout::precision_label(self.dims.fp8, self.dims.kv_fp8),
                    if params.temperature > 0.0 { "sampled" } else { "greedy" }
                ),
                drafted: out.drafted,
                draft_accepted: out.accepted,
                ..GenReport::default()
            });
        }
        self.requests += 1;
        // reuse: a drafter gets no context for the rows the plain loop feeds
        if self.mtp.is_some() {
            self.reuse.hold_before(prompt_ids.len());
        }

        // ---- DECODE, enqueue-ahead: greedy or on-card sampled steps the card picks itself,
        // with no host turn between steps (`verified/step_ahead.bend`, the Qwen and Gemma loops'
        // laws) ----
        let sampled = params.temperature > 0.0;
        let ahead = self.lanes.is_none()
            && reader.is_none()
            && crate::circuit_breaker::fast_paths_kept()
            && !self.step_prefill
            && self.cal.is_none()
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
                self.verify_check > 0 || params.sample_check,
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
                reused_tokens: start as u64,
                prefix_common: prefix_common as u64,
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
                method: method.to_string(),
                ..GenReport::default()
            });
        }

        // ---- DECODE: one monolithic launch per token ----
        // a bucket compiled on first use is not decode time: build the first one before the clock
        let mut bucket = step_bucket(
            (prompt_ids.len() as u64 + 1).div_ceil(IK_CHUNK),
            self.max_chunks,
        );
        if !stopped_by_eos && !stopped_by_cancel && budget.remaining() > 0 {
            self.ensure_step_mode(1, bucket, sampled_card)?;
        }
        let keep_logits = self.verify_check > 0 && params.temperature <= 0.0;
        let mut step_logits: Vec<Vec<u8>> = Vec::new();
        let t_decode = Instant::now();
        let mut compile_ms = 0.0f64;
        let mut cur_tok = first_tok;
        let mut decode_steps = 0usize;
        while !stopped_by_eos && !stopped_by_cancel && budget.remaining() > 0 {
            if is_cancelled() {
                stopped_by_cancel = true;
                break;
            }
            let cursor_val = (prompt_ids.len() + decode_steps) as u64;
            let need = step_bucket((cursor_val + 1).div_ceil(IK_CHUNK), self.max_chunks);
            if need != bucket {
                let t0 = Instant::now();
                self.ensure_step_mode(1, need, sampled_card)?;
                compile_ms += t0.elapsed().as_secs_f64() * 1000.0;
                bucket = need;
            }
            let mut next_tok = self.run_step(cur_tok, cursor_val, bucket, params)?;
            let tl = insight_rt::last(self);
            if keep_logits {
                step_logits.push(self.read_step_logits(1)?);
            }
            if let Some(r) = reader.as_mut() {
                let logits = self.step_act_addr["logits"].0;
                let mut row = self.read_logits_row(logits, 0, cursor_val as u32)?;
                next_tok = r.pick(params, &mut row, cursor_val)?;
            }
            let next_tok = if params.force_tokens.is_some() {
                let logits_hbm = self.step_act_addr["logits"].0;
                self.apply_force(
                    params,
                    decode_steps + 1,
                    next_tok,
                    logits_hbm,
                    &mut forcing,
                )?
            } else {
                next_tok
            };
            // step taps: this step's row, with the token the next step reads (a forced one under
            // teacher forcing)
            insight_rt::step(self, insight_rt::Path::K0, tl, 1, cursor_val, &[cur_tok], &[next_tok])?;
            self.push_logprob(self.step_act_addr["logits"].0, params, next_tok)?;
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
        if keep_logits && !stopped_by_cancel {
            self.verify_check_run(prompt_ids.len(), &generated, &step_logits)?;
        }
        // one token per launch
        let rates = graph_shared::step_rates(decode_steps as u64, decode_steps as u64, decode_ms);
        Ok(GenReport {
            prompt_tokens: prompt_ids.len(),
            reused_tokens: start as u64,
            prefix_common: prefix_common as u64,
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
            method: method.to_string(),
            sample_check_rows: self.samp_check_rows,
            sample_check_mismatches: self.samp_check_bad,
            ..GenReport::default()
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// The count `prefill_begin` starts from is the number of tiles the prefill runs, so the last
    /// tile (`tiles_left == 0` after it) is the one that reaches the prompt's end, also when a
    /// tail at the context's end splits into several tiles.
    #[test]
    fn the_prefill_tile_count_is_the_tile_walks_length() {
        let max_ctx = 2 * IK_CHUNK;
        let max_chunks = 2;
        for tile in [1u64, 7, 64, 256] {
            for start in [0u64, 5, 300, max_ctx - 300, max_ctx - 3] {
                for len in [start, start + 1, start + 6, start + 63, start + 64, start + 65, start + 300, max_ctx] {
                    let len = len.min(max_ctx);
                    let (mut pos, mut n) = (start, 0u64);
                    while pos < len {
                        let (tv, ..) = ik_tile_at(pos, len - pos, tile, max_ctx, max_chunks);
                        pos += tv;
                        n += 1;
                    }
                    assert_eq!(ik_prefill_tiles(start, len, tile, max_ctx, max_chunks), n, "{start}..{len} tile {tile}");
                    assert_eq!(n == 0, start >= len);
                }
            }
        }
        assert_eq!(ik_prefill_tiles(0, 10, 0, max_ctx, max_chunks), 0);
        // a 300-row tail at the context's end: 256, 32, 8 and 4 rows
        assert_eq!(ik_prefill_tiles(max_ctx - 300, max_ctx, 256, max_ctx, max_chunks), 4);
    }

    /// The build's key set holds every `(tile width, bucket)` a prefill launches, for every
    /// prompt length up to the context and every row prefix reuse can start it at, with and
    /// without the drafter's rows (they do not move the context's end). Lanes run the same
    /// `prefill_tiles` of the one engine.
    #[test]
    fn build_cache_keys_are_every_key_a_prompt_launches() {
        for (max_ctx, tile) in [(IK_CHUNK, 64u64), (2 * IK_CHUNK, IK_MAX_PREFILL_TILE)] {
            let max_chunks = max_ctx / IK_CHUNK;
            let keys = ik_prefill_keys(max_ctx, tile, max_chunks);
            let step = |pos, left| {
                let (tv, t, nch) = ik_tile_at(pos, left, tile, max_ctx, max_chunks);
                (tv, (t, nch))
            };
            let mut launched = std::collections::BTreeSet::new();
            // every start on a coarse grid and near the end, every length from it
            let starts = (0..max_ctx).step_by(331).chain(max_ctx - 2 * tile..max_ctx);
            for start in starts {
                for len in start + 1..=max_ctx {
                    for k in crate::engine::prefill_shapes::walk(start, len, &step) {
                        assert!(keys.contains(&k), "ctx {max_ctx} tile {tile} {start}..{len}: {k:?}");
                        launched.insert(k);
                    }
                }
            }
            assert_eq!(keys, launched, "ctx {max_ctx} tile {tile}");
            // every width is the ladder's or a smaller ladder piece of a tail at the context's end
            // (the build compiles them all: no tile is left to its first use)
            let buckets = crate::engine::graph_shared::step_buckets(max_chunks);
            for &(t, b) in &keys {
                assert!(crate::engine::prefill_shapes::is_ladder_width(t, tile) && t <= tile, "T={t}");
                if t < IK_MIN_PREFILL_TILE {
                    assert!(t.is_power_of_two());
                    assert_eq!(b, *buckets.last().unwrap(), "T={t}");
                }
            }
            let widths: std::collections::BTreeSet<u64> = keys.iter().map(|k| k.0).collect();
            assert!(widths.len() as u64 <= 64 - tile.leading_zeros() as u64 + 3, "{widths:?}");
        }
    }

    #[test]
    fn inkling_text_tail_recipes_match_the_first_chunk() {
        let dims = IkDims::from_spec(&mini(), 128).unwrap();
        for max_chunks in [1, 2, 8, 32, 64] {
            let buckets = crate::engine::graph_shared::step_buckets(max_chunks);
            assert_eq!(buckets[0], step_bucket(1, max_chunks));
        }
        let max_ctx = 2 * IK_CHUNK;
        let keys = ik_prefill_keys(max_ctx, 128, 2);
        // what the build compiles for a narrow tile (a sliding layer once, at bucket 0) is what
        // `ensure_app` compiles at the bucket the tile runs in
        for &(t, b) in keys.iter().filter(|k| k.0 < 128) {
            for kind in dims.kinds() {
                let built_b = if kind.sliding { 0 } else { b };
                let built = try_build_app_graph(&dims, kind, t, max_ctx, built_b, &[]).unwrap();
                let run = try_build_app_graph(&dims, kind, t, max_ctx, b, &[]).unwrap();
                assert_eq!(built.recipe_name(), run.recipe_name());
                assert_eq!(built.fingerprint("test"), run.fingerprint("test"));
            }
        }
    }

    pub(in crate::engine) fn mini() -> ModelSpec {
        ModelSpec::from_config_json(&mini_config()).unwrap()
    }

    pub(super) fn mini_config() -> String {
        let local: Vec<String> = (0..24u32)
            .filter(|l| (l + 1) % 6 != 0)
            .map(|l| l.to_string())
            .collect();
        format!(
            r#"{{"architectures":["Inkling2LoopForConditionalGeneration"],"model_type":"inkling2_loop","eos_token_id":200006,
            "text_config":{{"model_type":"inkling2_loop_text","hidden_size":2304,"num_hidden_layers":24,"vocab_size":201024,
            "num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,"d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,
            "log_scaling_alpha":0.1,"rms_norm_eps":1e-06,"qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,
            "local_layer_ids":[{}],"sconv_kernel_size":4,"unpadded_vocab_size":200058,"final_logit_softcapping":30.0,
            "sliding_window_size":1024,"n_layers_per_attn_res_block":6,"n_routed_experts":128,"num_experts_per_tok":8,
            "intermediate_size":1152,"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"route_scale":8.0,
            "loop_config":{{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}}}}"#,
            local.join(",")
        )
    }

    #[test]
    fn dims_of_the_mini() {
        let d = IkDims::from_spec(&mini(), 1).unwrap();
        assert_eq!((d.hid, d.nh, d.nkv, d.gq), (2304, 24, 8, 3));
        assert_eq!((d.ne, d.ek, d.ef), (128, 8, 1152));
        assert_eq!((d.apps.len(), d.n_layers), (48, 24));
        assert_eq!((d.ring, d.hist), (2048, 128));
        assert_eq!((d.qw, d.bw, d.boff), (6528, 1152, 1087));
        assert_eq!((d.kxw(true), d.kxw(false)), (1024, 1152));
        assert_eq!((d.vocab_in, d.vocab_out, d.vocab_pad), (201024, 200058, 200064));
        assert_eq!(d.kinds().len(), 4);
    }

    #[test]
    fn step_graph_has_one_state_set_per_application() {
        let d = IkDims::from_spec(&mini(), 1).unwrap();
        let gb = build_step_graph(&d, 8192, 2, 1, &[]);
        let specs = gb.persistent_tensor_specs();
        let dims_of = |n: &str| {
            specs
                .iter()
                .find(|(name, ..)| name == n)
                .unwrap_or_else(|| panic!("tensor {n}"))
                .2
                .clone()
        };
        // a sliding application keeps a ring, a global one a chunked cache of its bucket
        assert_eq!(dims_of("A0_kring"), vec![128, 2048, 8]);
        assert_eq!(dims_of("A5_kcache"), vec![128, 4096, 16]);
        // the three passes of the looped global layer 11 have three caches and share its weights
        for a in [11, 23, 35] {
            assert_eq!(dims_of(&format!("A{a}_vcache")), vec![128, 4096, 16]);
        }
        assert_eq!(dims_of("L11_W_qx"), vec![2304, 6528]);
        assert_eq!(specs.iter().filter(|(n, ..)| n.ends_with("_W_qx")).count(), 24);
        // messages and their gates only in the later passes
        assert!(specs.iter().any(|(n, ..)| n == "A18_msg"));
        assert!(!specs.iter().any(|(n, ..)| n == "A6_msg"));
        assert_eq!(dims_of("L6_W_gf_q"), vec![64, 4608, 1]);
        assert_eq!(dims_of("A18_go_mlp"), vec![2304, 1, 1]);
        // the wide expert matrices and the readout
        assert_eq!(dims_of("L0_W_gate"), vec![2304, 147456]);
        assert_eq!(dims_of("L0_W_down"), vec![147456, 2304]);
        assert_eq!(dims_of("logits"), vec![200064, 1]);
        assert_eq!(dims_of("A5_bias3"), vec![9216, 3, 1]);
    }

    #[test]
    fn plan_of_the_mini_matches_the_shapes() {
        let spec = mini();
        let [w, kv, rings, acts] = hbm_plan_bytes(&spec, 262144, 64).unwrap();
        // 24 layers of experts in BF16 are 49 GB of the weights
        assert!(w > 50_000_000_000 && w < 56_000_000_000, "weights {w}");
        // 8 global applications x K and V x 8 heads x 128 channels x 2 bytes per position
        assert_eq!(kv, 8 * 2 * 8 * 128 * 2 * 262144);
        assert!(rings < 1_000_000_000, "rings {rings}");
        assert!(acts > 0);
        // every name the plan sorted is one the roles know
        let d = IkDims::from_spec(&spec, 64).unwrap();
        let p = IkPlan::build(&d, 262144, 64, 64, 1);
        assert!(p.weights.keys().all(|n| is_weight_name(n)));
        assert!(p.kv.keys().all(|n| is_kv_name(n) && n.ends_with("cache")));
        assert!(p.pf_scratch.keys().all(|n| !is_weight_name(n) && !is_kv_name(n) && !is_hist_name(n)));
        assert!(p.pf_bufs <= 8);
    }

    #[test]
    fn names_split_into_roles() {
        assert_eq!(split_name("L12_W_qx"), Some(('L', Some(12), "W_qx")));
        assert_eq!(split_name("A_ctl"), Some(('A', None, "ctl")));
        assert!(is_weight_name("A7_ctl") && is_weight_name("tau") && is_weight_name("L3_rb"));
        assert!(is_kv_name("A5_kcache") && is_kv_name("A_vring") && !is_kv_name("A5_kraw"));
        assert!(is_hist_name("A5_kraw") && is_hist_name("A_mraw"));
        assert!(is_prefill_special("cursor") && is_prefill_special(SECOND_HALF));
        assert!(is_prefill_special("S3") && is_prefill_special("P0") && is_prefill_special("ph"));
        assert!(!is_prefill_special("A_scores"));
    }

    #[test]
    fn routed_step_and_app_graphs_use_w4_and_w8_contracts() {
        let mut fmts = vec![packer::IkExpertFmt::W4; 24];
        for f in fmts.iter_mut().skip(20) {
            *f = packer::IkExpertFmt::W8;
        }
        let d = IkDims::from_spec(&mini(), 128)
            .unwrap()
            .with_routed(true, fmts.clone());
        let step = build_step_graph(&d, 8192, 2, 1, &[]);
        let specs = step.persistent_tensor_specs();
        let dims_of = |n: &str| {
            specs
                .iter()
                .find(|(name, ..)| name == n)
                .unwrap_or_else(|| panic!("tensor {n}"))
                .2
                .clone()
        };
        assert_eq!(dims_of("ik_nvfp4_lut"), vec![256]);
        assert_eq!(dims_of("L0_W13_c"), vec![256, 1152, 9, 128]);
        assert_eq!(dims_of("L0_W13_s"), vec![256, 144, 9, 128]);
        assert_eq!(dims_of("L0_W2_c"), vec![256, 576, 9, 128]);
        assert_eq!(dims_of("L0_W2_s"), vec![256, 72, 9, 128]);
        assert_eq!(dims_of("L20_W13_c"), vec![256, 2304, 9, 128]);
        assert_eq!(dims_of("L20_W13_s"), vec![256, 72, 9, 128]);
        assert_eq!(dims_of("L20_W2_c"), vec![256, 1152, 9, 128]);
        assert_eq!(dims_of("L20_W2_s"), vec![256, 36, 9, 128]);
        assert_eq!(dims_of("A0_rids"), vec![8, 1]);
        assert_eq!(dims_of("A0_rw"), vec![8, 1]);
        assert_eq!(dims_of("A0_plan"), vec![64]);
        let nodes = step.node_io_views();
        assert!(nodes.iter().any(|n| n.guid == "gaudium_ik_w4_gu"));
        assert!(nodes.iter().any(|n| n.guid == "gaudium_ik_w8_gu"));
        assert!(!nodes.iter().any(|n| n.guid == "gaudium_ik_moe_act"));
        assert_eq!(d.step_tag(), "_Rfffff");

        let p = IkPlan::build(&d, 262144, 64, 128, 5);
        assert!(p.weights.keys().all(|n| is_weight_name(n)));
        let w = p.weights_bytes();
        // 20 W4 layers + 4 W8 layers + shared/unembed ≈ 20.35 GB (< 21.5 GB vs ~53 GB BF16)
        assert!(w > 18_000_000_000 && w < 21_500_000_000, "routed weights {w}");
    }

    #[test]
    fn sampled_step_and_head_graphs_add_softcap_and_sampler_contracts() {
        let d = IkDims::from_spec(&mini(), 1).unwrap();
        let greedy_step = build_step_graph(&d, 8192, 2, 1, &[]);
        let samp_step = build_step_graph_samp(&d, 8192, 2, 1, &[]);
        assert_ne!(greedy_step.fingerprint("x"), samp_step.fingerprint("x"));

        let g_names: Vec<String> = greedy_step
            .persistent_tensor_specs()
            .into_iter()
            .map(|t| t.0)
            .collect();
        let s_names: Vec<String> = samp_step
            .persistent_tensor_specs()
            .into_iter()
            .map(|t| t.0)
            .collect();
        let mut extra: Vec<&str> = s_names
            .iter()
            .filter(|n| !g_names.contains(n))
            .map(String::as_str)
            .collect();
        extra.sort_unstable();
        assert_eq!(extra, ["samp_f", "samp_i", "samp_rsel"]);

        let nodes = samp_step.node_io_views();
        assert!(nodes.iter().any(|n| n.guid == "gaudium_ik_softcap"));
        assert!(!nodes.iter().any(|n| n.guid == "gaudium_ik_argmax"));
        let gum = nodes
            .iter()
            .find(|n| n.guid == "gaudium_samp_gumbel")
            .unwrap();
        assert_eq!(gum.inputs[2].name, "cursor");

        let samp_head = build_head_graph_samp(&d, &[]);
        let h_nodes = samp_head.node_io_views();
        assert!(h_nodes.iter().any(|n| n.guid == "gaudium_ik_softcap"));
        let h_gum = h_nodes
            .iter()
            .find(|n| n.guid == "gaudium_samp_gumbel")
            .unwrap();
        assert_eq!(h_gum.inputs[2].name, "samp_pos0");
    }

    #[test]
    fn routed_and_sampled_graphs_have_unique_tensor_names() {
        let mut fmts = vec![packer::IkExpertFmt::W4; 24];
        for f in fmts.iter_mut().skip(20) {
            *f = packer::IkExpertFmt::W8;
        }
        let d = IkDims::from_spec(&mini(), 128)
            .unwrap()
            .with_routed(true, fmts);
        let check_unique = |label: &str, gb: GraphBuilder| {
            let mut by_id = std::collections::BTreeMap::new();
            let mut nodes = std::collections::HashSet::new();
            for n in gb.node_io_views() {
                assert!(
                    nodes.insert(n.name.to_string()),
                    "{label}: duplicate node {}",
                    n.name
                );
                for t in n.inputs.into_iter().chain(n.outputs) {
                    by_id.insert(t.id, t.name.to_string());
                }
            }
            let mut seen = std::collections::HashSet::new();
            for (id, name) in by_id {
                assert!(seen.insert(name.clone()), "{label}: duplicate tensor {name} (id={id})");
            }
        };
        check_unique("step1", build_step_graph(&d, 8192, 1, 1, &[]));
        check_unique("sstep1", build_step_graph_samp(&d, 8192, 1, 1, &[]));
        check_unique("shead", build_head_graph_samp(&d, &[]));
        check_unique("embed", build_embed_graph(&d, 128, &[]));
        check_unique("final", build_final_graph(&d, 128, &[]));
        check_unique("head", build_head_graph(&d, &[]));
        for k in d.kinds() {
            check_unique(k.tag(), build_app_graph(&d, k, 128, 8192, 1, &[]));
        }
    }

    #[test]
    fn ikr_decide_moe_and_spec_draft_k_contracts() {
        use crate::verified::{ikr_decide_moe, IkMoeDecision, IkMoeForm};
        assert_eq!(
            ikr_decide_moe(true, IkMoeForm::IkMoeAuto, true),
            IkMoeDecision::IkDecRouted
        );
        assert_eq!(
            ikr_decide_moe(true, IkMoeForm::IkMoeAuto, false),
            IkMoeDecision::IkDecDense
        );
        assert_eq!(
            ikr_decide_moe(false, IkMoeForm::IkMoeAuto, true),
            IkMoeDecision::IkDecDense
        );
        assert_eq!(
            ikr_decide_moe(true, IkMoeForm::IkMoeDense, true),
            IkMoeDecision::IkDecDense
        );
        assert_eq!(
            ikr_decide_moe(true, IkMoeForm::IkMoeRouted, true),
            IkMoeDecision::IkDecRouted
        );
        assert_eq!(
            ikr_decide_moe(true, IkMoeForm::IkMoeRouted, false),
            IkMoeDecision::IkDecRefused
        );

        assert_eq!(inkling2_spec_draft_k(true, 8, &[]), 1);
        assert_eq!(inkling2_spec_draft_k(false, 8, &[]), 7);
        assert_eq!(inkling2_spec_draft_k(true, 8, &[4]), 4);
        assert_eq!(inkling2_spec_draft_k(true, 8, &[15]), 7);
    }

    #[test]
    fn routed_plan_weights_match_verified_extents() {
        let mut fmts = vec![packer::IkExpertFmt::W4; 24];
        for f in fmts.iter_mut().skip(20) {
            *f = packer::IkExpertFmt::W8;
        }
        let d = IkDims::from_spec(&mini(), 128).unwrap().with_routed(true, fmts);
        let p = IkPlan::build(&d, 8192, 2, 128, 2);
        let gu_w4 = packer::routed_layer_extents(
            packer::IkExpertFmt::W4,
            d.hid,
            crate::verified::ikr_gu_tiles(d.ef),
            d.ne,
        )
        .unwrap();
        let dn_w8 = packer::routed_layer_extents(
            packer::IkExpertFmt::W8,
            d.ef,
            crate::verified::ikr_dn_tiles(d.hid),
            d.ne,
        )
        .unwrap();
        assert_eq!(p.weights.get("L0_W13_c"), Some(&gu_w4.code_bytes));
        assert_eq!(p.weights.get("L0_W13_s"), Some(&gu_w4.scale_bytes));
        assert_eq!(p.weights.get("L20_W2_c"), Some(&dn_w8.code_bytes));
        assert_eq!(p.weights.get("L20_W2_s"), Some(&dn_w8.scale_bytes));
    }

    #[test]
    fn wide_routed_tiles_run_dense_experts_and_the_plan_bounds_both_forms() {
        assert!(!ik_dense_prefill(false, 256));
        assert!(!ik_dense_prefill(true, IK_DENSE_PREFILL_MIN_ROWS - 1));
        assert!(ik_dense_prefill(true, IK_DENSE_PREFILL_MIN_ROWS));
        assert_eq!(ik_plan_app_widths(false, 256), vec![256]);
        assert_eq!(ik_plan_app_widths(true, 16), vec![16]);
        assert_eq!(ik_plan_app_widths(true, 256), vec![256, IK_DENSE_PREFILL_MIN_ROWS - 1]);
        // every width a prompt runs is bounded by a planned width of its form
        for tile in [8u64, 31, 32, 64, 128, 256] {
            let planned = ik_plan_app_widths(true, tile);
            for (t, _) in ik_prefill_keys(4096, tile, 1) {
                let dense = ik_dense_prefill(true, t);
                assert!(
                    planned.iter().any(|&p| ik_dense_prefill(true, p) == dense && p >= t),
                    "tile {tile}: width {t} has no planned bound"
                );
            }
        }
        // the dense form reads the routed pools and writes no routed buffers
        let d = IkDims::from_spec(&mini(), 64)
            .unwrap()
            .with_routed(true, vec![packer::IkExpertFmt::W4; 24]);
        let kind = d.kinds().into_iter().next().unwrap();
        let dense = try_build_app_graph(&d, kind, 64, 8192, 1, &[]).unwrap();
        let routed = try_build_app_graph(&d, kind, 16, 8192, 1, &[]).unwrap();
        let guids =
            |g: &GraphBuilder| g.node_io_views().iter().map(|n| n.guid.to_string()).collect::<Vec<_>>();
        assert!(guids(&dense).iter().any(|g| g == "gaudium_ik_deq_w4_gu"));
        assert!(!guids(&dense).iter().any(|g| g == "gaudium_ik_w4_gu"));
        assert!(guids(&routed).iter().any(|g| g == "gaudium_ik_w4_gu"));
        assert!(!guids(&routed).iter().any(|g| g.starts_with("gaudium_ik_deq")));
    }

    #[test]
    fn prefill_tile_start_today() {
        use crate::verified::ikr_prefill_tile as tile;
        // today's limits (the laws only bound the result)
        assert_eq!(tile(256, false, IK_ROUTED_MAX_PREFILL_TILE, IK_MAX_PREFILL_TILE), 256);
        assert_eq!(tile(1000, false, IK_ROUTED_MAX_PREFILL_TILE, IK_MAX_PREFILL_TILE), 256);
        assert_eq!(tile(256, true, IK_ROUTED_MAX_PREFILL_TILE, IK_MAX_PREFILL_TILE), 256);
        assert_eq!(tile(64, true, IK_ROUTED_MAX_PREFILL_TILE, IK_MAX_PREFILL_TILE), 64);
        assert_eq!(tile(0, true, IK_ROUTED_MAX_PREFILL_TILE, IK_MAX_PREFILL_TILE), 1);
    }

    #[test]
    fn plan_sizing_goes_through_the_verified_core() {
        use crate::verified::{ikh_buf_bytes, ikh_buf_unit, ikh_bytes_add, ikh_plan_add, ikh_stack};
        // today's arena unit and rounding (the laws only bound them)
        assert_eq!(ikh_buf_unit(), 256);
        assert_eq!(ikh_buf_bytes(0), Some(256));
        assert_eq!(ikh_buf_bytes(1), Some(256));
        assert_eq!(ikh_buf_bytes(256), Some(256));
        assert_eq!(ikh_buf_bytes(257), Some(512));
        assert_eq!(ikh_buf_bytes(u64::MAX - 255), Some(u64::MAX - 255));
        assert_eq!(ikh_buf_bytes(u64::MAX - 254), None);
        assert_eq!(align256(1000), 1024);
        assert_eq!(checked_align256(u64::MAX).ok(), None);
        // a hostile tower or drafter size is refused before the (panicking) ledger sees it (#157)
        assert_eq!(checked_bytes([1, 256, 257]), Ok(256 + 256 + 512));
        assert!(ik_vocab_ok(10, 10).is_ok() && ik_vocab_ok(12, 10).is_ok());
        assert_eq!(ik_prefill_tile_next(IK_MIN_PREFILL_TILE), None);
        assert_eq!(ik_prefill_tile_next(256), Some(128));
        assert_eq!(ik_prefill_tile_next(IK_MIN_PREFILL_TILE + 1), Some((IK_MIN_PREFILL_TILE + 1) / 2));
        for t in IK_MIN_PREFILL_TILE + 1..1024 {
            let n = ik_prefill_tile_next(t).unwrap();
            assert!(n >= 1 && n < t);
        }
        assert!(ik_vocab_ok(10, 11).is_err() && ik_vocab_ok(10, 0).is_err());
        assert!(checked_bytes([u64::MAX]).is_err());
        assert!(checked_bytes([u64::MAX - 1024, u64::MAX - 1024]).is_err());
        // dense extents
        assert_eq!(ikh_stack(2, 3), Some(6));
        assert_eq!(ikh_stack(1 << 33, 1 << 31), None);
        assert_eq!(checked_tensor_bytes("t", 2, &[4, 8, 3]), Ok(192));
        assert_eq!(checked_tensor_bytes("t", 4, &[]), Ok(4));
        assert!(checked_tensor_bytes("t", 2, &[1 << 32, 1 << 32]).is_err());
        // running totals
        assert_eq!(ikh_plan_add(512, 1), Some(768));
        assert_eq!(ikh_plan_add(u64::MAX - 256, 1), Some(u64::MAX));
        assert_eq!(ikh_plan_add(u64::MAX - 255, 1), None);
        assert_eq!(ikh_bytes_add(7, 9), Some(16));
        assert_eq!(ikh_bytes_add(u64::MAX, 1), None);
    }

    #[test]
    fn routed_extent_overflow_is_refused_without_panicking() {
        use crate::verified::{ikr_decide_moe, IkMoeDecision, IkMoeForm};

        let mut huge = mini();
        huge.hidden = 1 << 26;
        huge.moe_intermediate = 1 << 30;
        huge.n_experts = 128;
        assert!(!inkling2_routed_ok(&huge));

        // Explicit Routed is refused cleanly before graph building.
        assert_eq!(
            ikr_decide_moe(true, IkMoeForm::IkMoeRouted, inkling2_routed_ok(&huge)),
            IkMoeDecision::IkDecRefused
        );
        let mut huge_routed = huge.clone();
        huge_routed.moe_routed = true;
        assert!(hbm_plan_bytes(&huge_routed, 8192, 64).is_err());
        let d_routed = IkDims::from_spec(&huge_routed, 64).unwrap();
        assert!(try_build_step_graph(&d_routed, 8192, 2, 1, &[]).is_err());
        assert!(IkPlan::try_build(&d_routed, 8192, 2, 64, 1).is_err());

        // Auto falls back to Dense, which refuses tensor-byte / plan-total overflows without panicking.
        assert_eq!(
            ikr_decide_moe(true, IkMoeForm::IkMoeAuto, inkling2_routed_ok(&huge)),
            IkMoeDecision::IkDecDense
        );
        let mut huge_dense = huge.clone();
        huge_dense.moe_routed = false;
        assert!(hbm_plan_bytes(&huge_dense, 8192, 64).is_err());
        let d_dense = IkDims::from_spec(&huge_dense, 64).unwrap();
        assert!(IkPlan::try_build(&d_dense, 8192, 2, 64, 1).is_err());

        // Multi-layer sum overflow: each dense tensor fits u64 individually (~4.6e18 bytes)
        // while 24 layers exceed u64::MAX in the HBM ledger total.
        let mut multi_huge = mini();
        multi_huge.hidden = 1 << 25;
        multi_huge.moe_intermediate = 1 << 29;
        multi_huge.n_experts = 128;
        multi_huge.moe_routed = false;
        assert!(hbm_plan_bytes(&multi_huge, 8192, 64).is_err());
        let d_multi = IkDims::from_spec(&multi_huge, 64).unwrap();
        assert!(IkPlan::try_build(&d_multi, 8192, 2, 64, 1).is_err());

        // Near-max plan fitting under `IkPlan::try_build` must still refuse load ledger overflow
        // when workspace/reuse/headroom push the combined sum past `u64::MAX`.
        let mut vocab_huge = mini();
        vocab_huge.vocab = 4_003_199_657_354_169;
        let d_vocab = IkDims::from_spec(&vocab_huge, 64).unwrap();
        let p_vocab = IkPlan::try_build(&d_vocab, 8192, 2, 64, 1).unwrap();
        // (a workspace 512 MiB above the floor is the push; the load keeps no headroom of its own)
        let ws_push = MIN_SHARED_WORKSPACE_BYTES + (512 << 20);
        assert!(try_load_ledger(&p_vocab, ws_push, None, None, true).is_err());
        assert!(try_load_ledger(&p_vocab, ws_push, None, None, false).is_err());
    }

    #[test]
    fn fp8_and_kv8_modes_plan_and_build_valid_graphs() {
        let p_bf = IkPlan::try_build(
            &IkDims::from_spec(&mini(), 8).unwrap(),
            8192,
            2,
            8,
            8,
        )
        .unwrap();
        for fp8 in [false, true] {
            for kv_fp8 in [false, true] {
                let mut spec = mini();
                spec.inkling2.as_mut().unwrap().window = 64; // smaller than 256 so ikf_kv_ring_min triggers under kv_fp8
                spec.inkling2.as_mut().unwrap().rel_extent = 64;
                let d = IkDims::from_spec(&spec, 8)
                    .unwrap()
                    .with_fp8(fp8)
                    .with_kv_fp8(kv_fp8, 8192)
                    .unwrap();
                if kv_fp8 {
                    assert!(d.ring >= 256 && d.ring % 256 == 0);
                }
                let mut step = try_build_step_graph(&d, 8192, 2, 8, &[]).unwrap();
                assert_eq!(step.fp8_weights(), fp8);
                // the K/V ring and cache are kept: reuse off in BF16 as in FP8 (#198)
                step.set_noreuse(false);
                assert!(step.persistent_reuse_off());
                assert!(crate::engine::shared::drafts::dspine::tests::assert_partial_caches_kept(&step) > 0);
                let specs: BTreeMap<String, SynDataType> = step
                    .persistent_tensor_specs()
                    .into_iter()
                    .map(|(n, dt, _, _)| (n, dt))
                    .collect();
                let expect_w = if fp8 {
                    SynDataType::Fp8_143
                } else {
                    SynDataType::Bf16
                };
                let expect_kv = if kv_fp8 {
                    SynDataType::Fp8_143
                } else {
                    SynDataType::Bf16
                };
                assert_eq!(specs["L0_W_qx"], expect_w);
                assert_eq!(specs["L0_W_o"], expect_w);
                assert_eq!(specs["A0_kring"], expect_kv);
                assert_eq!(specs["A5_kcache"], expect_kv);
                assert_eq!(specs["A5_P"], expect_kv);
                assert_eq!(specs["A0_qb"], expect_kv);
                assert_eq!(specs.contains_key("A0_xq_cs"), fp8);
                assert_eq!(specs.contains_key("L0_W_qx_scale"), fp8);
                assert!(is_weight_name("A0_xq_cs"));
                assert!(is_weight_name("A_xq_sa"));

                let mut app = try_build_app_graph(
                    &d,
                    IkKind {
                        sliding: false,
                        msgs: false,
                        expert_fmt: None,
                    },
                    64,
                    8192,
                    2,
                    &[],
                )
                .unwrap();
                assert_eq!(app.fp8_weights(), fp8);
                app.set_noreuse(false);
                assert!(app.persistent_reuse_off());
                assert!(crate::engine::shared::drafts::dspine::tests::assert_partial_caches_kept(&app) > 0);
            }
        }
        let d_fp8 = IkDims::from_spec(&mini(), 8).unwrap().with_fp8(true);
        let p_fp8 = IkPlan::try_build(&d_fp8, 8192, 2, 8, 8).unwrap();
        assert!(p_fp8.weights_bytes() < p_bf.weights_bytes());

        let d_kv8 = IkDims::from_spec(&mini(), 8)
            .unwrap()
            .with_kv_fp8(true, 8192)
            .unwrap();
        let p_kv8 = IkPlan::try_build(&d_kv8, 8192, 2, 8, 8).unwrap();
        assert!(p_kv8.kv_bytes() < p_bf.kv_bytes());
        assert!(p_kv8.ring_bytes() < p_bf.ring_bytes());
    }

    #[test]
    fn mem_report_covers_routed_fp8_mtp_and_prefix_reuse() {
        let mut spec = mini();
        spec.moe_routed = true;
        let fmt = vec![packer::IkExpertFmt::W4; spec.n_layers as usize];
        let d = IkDims::from_spec(&spec, 64)
            .unwrap()
            .with_routed(true, fmt)
            .with_fp8(true)
            .with_kv_fp8(true, 8192)
            .unwrap();
        let mtp_json = r#"{"mtp_config": {"hidden_size": 2304, "num_hidden_layers": 3,
            "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
            "intermediate_size": 9216, "q_bias": false, "o_bias": false, "rms_norm_eps": 1e-06,
            "rope_theta": 1000000.0, "local_layer_ids": [0, 2], "sliding_window_size": 1024,
            "block_size": 8, "markov_rank": 256, "markov_head_type": "rnn_hidden",
            "target_layer_ids": [5, 23, 41, 48]}}"#;
        let mtp_cfg = mtp::MtpConfig::from_config_json(mtp_json).unwrap();
        let mtp_g = mtp::MtpGeom::new(mtp_cfg, &d, 8192, 64).unwrap();
        let mtp_p = mtp::MtpPlan::build(&mtp_g);
        let p = IkPlan::try_build(&d, 8192, 2, 64, 8).unwrap();
        let vis_cfg = r#"{"vision_config":{"model_type":"inkling2_vision","hidden_size":1024,
            "num_hidden_layers":2,"num_attention_heads":16,"intermediate_size":4096,
            "native_patch_size":20,"adapter_merge_size":2,"posemb_grid_size":32,
            "projection_hidden_dim":4096,"text_hidden_size":2304,"num_channels":3}}"#;
        let vis_dims = vision::IkvDims::from_config_json(vis_cfg).unwrap();
        let vis_plan = vision::IkvPlan::new(vis_dims, &d, 1024, 1024, 64).unwrap();
        let ws = MIN_SHARED_WORKSPACE_BYTES;
        let ledger =
            try_load_ledger(&p, ws, Some(&vis_plan), Some((&mtp_p, &mtp_g)), true).unwrap();
        let r = build_mem_report(
            &p,
            ws,
            Some(&vis_plan),
            Some((&mtp_p, &mtp_g)),
            true,
            "Inkling-2-Mini",
            &d,
            8192,
            64,
            8,
        );
        assert_eq!(r.total_bytes(), ledger.total_bytes());
        assert!(r.unclassified().is_empty(), "{:?}", r.unclassified());
        assert!(r.part_bytes("target-moe") > 0);
        assert!(r.part_bytes("target-scales") > 0);
        assert!(r.part_bytes("drafter") > 0);
        assert!(r.part_bytes("kv-drafter") > 0);
        assert!(r.part_bytes("prefix") > 0);
        assert!(r.part_bytes("verify") > 0);
        assert!(r.part_bytes("vision") > 0);
        assert!(r.part_bytes("prefill-scratch") > 0);
    }

    #[test]
    fn final_workspace_growth_disables_snap_to_preserve_multilane_fit() {
        let d = IkDims::from_spec(&mini(), 64).unwrap();
        let p = IkPlan::try_build(&d, 8192, 2, 64, 8).unwrap();
        let ws_small = MIN_SHARED_WORKSPACE_BYTES;
        let ws_large = ws_small + 32 * 1024 * 1024;
        let lp_small_snap = lanes::IkLanePlan::try_build(
            &d, &p, 8192, 2, ws_small, None, None, true, 8, 2, true,
        )
        .unwrap();
        let lp_large_snap = lanes::IkLanePlan::try_build(
            &d, &p, 8192, 2, ws_large, None, None, true, 8, 2, true,
        )
        .unwrap();
        let lp_large_nosnap = lanes::IkLanePlan::try_build(
            &d, &p, 8192, 2, ws_large, None, None, true, 8, 2, false,
        )
        .unwrap();
        // Set usable so `ws_small` + snap fits, `ws_large` + snap overflows, and `ws_large` nosnap fits.
        let small_total = lp_small_snap.total_bytes().unwrap();
        let large_snap_total = lp_large_snap.total_bytes().unwrap();
        let large_nosnap_total = lp_large_nosnap.total_bytes().unwrap();
        assert!(large_nosnap_total < large_snap_total);
        let usable = small_total.max(large_nosnap_total);
        assert!(usable < large_snap_total);

        let (lp_final, snap_on) = finalize_multilane_plan(
            &d,
            &p,
            8192,
            2,
            ws_large,
            None,
            None,
            true,
            8,
            2,
            true,
            Some(usable),
        )
        .unwrap();
        assert!(!snap_on);
        assert!(!lp_final.snap_on);
        let ledger = lp_final.record_ledger(&p, ws_large, None, None);
        let report = build_mem_report_with_lanes(
            &p,
            ws_large,
            None,
            None,
            snap_on,
            "Inkling-2-Mini",
            &d,
            8192,
            64,
            8,
            Some(&lp_final),
        );
        assert!(report.matches_plan(ledger.total_bytes()));
    }

    #[test]
    fn select_tile_for_ws_shrinks_tile_when_compiled_workspace_exceeds_min() {
        let spec = mini();
        let d64 = IkDims::from_spec(&spec, 64).unwrap();
        let p64 = IkPlan::try_build(&d64, 8192, 2, 64, 8).unwrap();
        let d32 = IkDims::from_spec(&spec, 32).unwrap();
        let p32 = IkPlan::try_build(&d32, 8192, 2, 32, 8).unwrap();
        let ws_min = MIN_SHARED_WORKSPACE_BYTES;
        let ws_compiled = ws_min + 256 * 1024 * 1024;
        let lp64_min =
            lanes::IkLanePlan::try_build(&d64, &p64, 8192, 2, ws_min, None, None, true, 8, 2, true)
                .unwrap();
        let lp64_ws = lanes::IkLanePlan::try_build(
            &d64, &p64, 8192, 2, ws_compiled, None, None, true, 8, 2, true,
        )
        .unwrap();
        let lp32_ws = lanes::IkLanePlan::try_build(
            &d32, &p32, 8192, 2, ws_compiled, None, None, true, 8, 2, true,
        )
        .unwrap();
        let t64_min = lp64_min.total_bytes().unwrap();
        let t64_ws = lp64_ws.total_bytes().unwrap();
        let t32_ws = lp32_ws.total_bytes().unwrap();
        assert!(t32_ws < t64_ws, "smaller tile must reduce multi-lane footprint");
        let usable = t32_ws.max(t64_min);
        assert!(usable < t64_ws);
        let free_hbm = usable + HBM_HEADROOM_BYTES;
        let check_ok = |_total: u64| Ok(());
        let layer_fmt = vec![packer::IkExpertFmt::W8; spec.n_layers as usize];

        let (t_init, _, _, _, _, _, snap_init) = select_tile_for_ws(
            &spec, false, &layer_fmt, false, false, None, &None, false, false, None, 8192, 2, 8,
            true, 2, 64, true, ws_min, free_hbm, true, &check_ok, false, None,
        )
        .unwrap();
        assert_eq!(t_init, 64);
        assert!(snap_init);

        let (t_retry, _, _, _, _, lp_retry, snap_retry) = select_tile_for_ws(
            &spec, false, &layer_fmt, false, false, None, &None, false, false, None, 8192, 2, 8,
            true, 2, 64, true, ws_compiled, free_hbm, true, &check_ok, false, None,
        )
        .unwrap();
        assert_eq!(t_retry, 32);
        assert!(snap_retry);
        assert!(lp_retry.unwrap().total_bytes().unwrap() <= usable);
    }

    #[test]
    fn ikl_lanes_ok_enforces_serial_debug_and_drafter_kind() {
        use crate::verified::{
            ikl_drafter_lane_safe, ikl_lanes_admit, ikl_lanes_ok, ikl_single_stream_only,
            DraftKind, LaneDrafter,
        };
        assert!(ikl_lanes_ok(true, false, false, false));
        assert!(ikl_lanes_ok(true, false, false, true));
        assert!(ikl_lanes_ok(true, false, true, true));
        assert!(!ikl_lanes_ok(false, false, false, false));
        assert!(!ikl_lanes_ok(true, true, false, false));
        assert!(!ikl_lanes_ok(true, true, true, true));
        assert!(!ikl_lanes_ok(true, false, true, false));

        // Verified concrete admission predicates in Bend (`ikl_lanes_admit` / `ikl_single_stream_only`).
        assert!(ikl_lanes_admit(
            true,
            false,
            false,
            false,
            0,
            false,
            false,
            false,
            DraftKind::DkOther,
            LaneDrafter::LdNone,
        ));
        assert!(ikl_lanes_admit(
            true,
            false,
            false,
            false,
            0,
            false,
            false,
            true,
            DraftKind::DkMtp,
            LaneDrafter::LdBatched,
        ));
        assert!(!ikl_single_stream_only(false, false, false, 0, false, false));
        for (fp8, dfp8, sp, vc, dp, mdp) in [
            (true, false, false, 0, false, false),
            (false, true, false, 0, false, false),
            (false, false, true, 0, false, false),
            (false, false, false, 2, false, false),
            (false, false, false, 0, true, false),
            (false, false, false, 0, false, true),
        ] {
            assert!(ikl_single_stream_only(fp8, dfp8, sp, vc, dp, mdp));
            assert!(!ikl_lanes_admit(
                true,
                fp8,
                dfp8,
                sp,
                vc,
                dp,
                mdp,
                false,
                DraftKind::DkOther,
                LaneDrafter::LdNone,
            ));
            assert!(!ikl_lanes_admit(
                true,
                fp8,
                dfp8,
                sp,
                vc,
                dp,
                mdp,
                true,
                DraftKind::DkMtp,
                LaneDrafter::LdBatched,
            ));
        }
        assert!(ikl_drafter_lane_safe(
            true,
            DraftKind::DkMtp,
            LaneDrafter::LdBatched,
        ));
        for (hk, dk, ld) in [
            (true, DraftKind::DkMtp, LaneDrafter::LdNone),
            (true, DraftKind::DkDFlash2, LaneDrafter::LdBatched),
            (true, DraftKind::DkDSpine, LaneDrafter::LdBatched),
            (true, DraftKind::DkOther, LaneDrafter::LdBatched),
            (false, DraftKind::DkMtp, LaneDrafter::LdBatched),
            (false, DraftKind::DkOther, LaneDrafter::LdDSpine),
            (false, DraftKind::DkOther, LaneDrafter::LdOther),
        ] {
            assert!(!ikl_drafter_lane_safe(hk, dk, ld));
            assert!(!ikl_lanes_admit(
                true, false, false, false, 0, false, false, hk, dk, ld,
            ));
        }
    }
}
