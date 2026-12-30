//! The Inkling 2 decoders (`inkling2`, `inkling2_loop`): the model's shapes, the graphs of its steps and
//! prompt tiles, its weight packers and its drafter. `direct` lowers the graphs to the programs a load runs.
//!
//! What the family needs from the chip, and how the graphs lay it out:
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
//! Speculative decoding verifies the last token and its drafts in one pass of several rows (a row of a
//! wider pass has the logits of a one-row step, so the stream is the `K = 0` stream). The drafts come
//! from the checkpoint's block drafter (`mtp.safetensors`; child module `mtp`), whose context is computed
//! from states that the prompt tiles and every verify pass leave behind.

use crate::core::inkling2::{
    final_states, hist_rows, msg_states, ring_slots, schedule, source_buffers_keep, wiring, IkApp,
    IkWire, IK_MAX_STATES,
};
use crate::engine::direct_pages::joint::{Attend, Heads, Numbers, PAGE};
use crate::engine::EngineConfig;
use crate::json::{parse_json, JsonValue};
use crate::model_spec::ModelSpec;
use crate::graph::GraphBuilder as NeutralGraph;
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, TensorId};
use crate::synapse::ops::u32_params;

pub use crate::engine::graph_shared::step_bucket;
use crate::verified::{
    align_up, ik_bias_off, ik_bias_width, ik_gate_off, ik_heads_width, ik_kx_width, ik_qx_width,
    ik_rel_off, ik_tile_last_row,
};

#[path = "inkling2_packer.rs"]
pub mod packer;

#[path = "inkling2_gguf.rs"]
pub mod gguf_source;

// Image input (vision tower, preprocessing, hand-over to the prefill).
#[path = "inkling2_vision.rs"]
pub mod vision;

// The block drafter of the checkpoint's `mtp.safetensors` (speculative decoding).
#[path = "inkling2_mtp.rs"]
pub mod mtp;
// FP8 weight quantization & activation calibration helpers.
#[path = "inkling2_fp8.rs"]
pub mod fp8;
// The step taps of the NIC-core features and the capture (`engine/insight/`).
#[path = "inkling2_insight.rs"]
mod insight_rt;
/// Default MTP draft widths announced by Direct Inkling 2 loads (widest first).
pub(crate) const DIRECT_MTP_WIDTHS: [u64; 3] = [7, 3, 1];

/// Family-owned Direct drafting facts shared between loaded workers and pre-load server planning.
pub(crate) const DIRECT_DRAFTING: crate::engine::shared::spec::DirectDrafting =
    crate::engine::shared::spec::DirectDrafting {
        samples: true,
        multi_lane_width: None,
        fixed_widths: &[("mtp", &DIRECT_MTP_WIDTHS)],
        beside_widths: None,
    };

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

/// Returns `GAUDIUM_IK_DUMP` if set in the environment.
pub fn dump_dir_from_env() -> Option<std::path::PathBuf> {
    std::env::var_os("GAUDIUM_IK_DUMP").map(std::path::PathBuf::from)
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

/// Rows of one chunk of a global layer's K / V cache (the softmax kernel stages one chunk).
pub const IK_CHUNK: u64 = 4096;
/// Smallest prefill tile whose applications expand the layer's packed experts to BF16 and run every
/// expert for every row on the matrix engine (with the routing weights masking the unselected ones)
/// in place of the routed W4/W8 kernels. The expansion costs the same at any width; the routed
/// kernels cost per row-expert pair. Measured on Inkling 2 Mini (#514), whole prompts: a 32-row
/// tile takes 204 ms dense and 414 ms routed, a 16-row tile 273 ms dense and 242 ms routed. Decode
/// and verify steps stay routed.
const IK_DENSE_PREFILL_MIN_ROWS: u64 = 32;

/// A prefill tile of `t` rows runs its routed experts in the dense form.
// TODO(rusty-bends-overhaul): dense prefill iff routed && t >= IK_DENSE_PREFILL_MIN_ROWS; plans size both forms' scratch
fn ik_dense_prefill(routed: bool, t: u64) -> bool {
    routed && t >= IK_DENSE_PREFILL_MIN_ROWS
}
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
    /// The rows of the prompt tiles that attend page by page ([`IkDims::pages`]; 0: none do).
    pub paged: u64,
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
            paged: 0,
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
        })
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
        t > 1 && t % 2 == 0 && t.saturating_mul(nch) > self.attend && !self.pages(t, nch)
    }

    /// Whether a prompt tile of `t` rows that reads `nch` chunks computes its global attention page by page,
    /// with its scores and probabilities in SRAM. Below [`PAGES_FROM`] chunks they fit HBM's way well, and
    /// a group of pages would compute more than the tile reads.
    pub(crate) fn pages(&self, t: u64, nch: u64) -> bool {
        self.paged != 0 && t == self.paged && nch >= PAGES_FROM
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

    if !sliding && d.pages(t, nch) {
        let parts = gb.add_persistent_tensor(format!("{own}ao_part"), f32t, &[128, r, b]);
        let stats = gb.add_persistent_tensor(format!("{own}stats"), f32t, &[64, 2, r, b]);
        gb.add_node(IK_PAGES, format!("{own}pages"), &[qb, bias, cursor, kc, vc], &[parts, stats], &u32_params(&[t as u32, d.boff as u32]));
        return Ok([parts, stats]);
    }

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
/// The scores, probabilities and value products of a prompt tile, page after page (Direct alone runs it).
const IK_PAGES: &str = "gaudium_ik_pages";
/// The fewest chunks a tile reads page by page.
pub(crate) const PAGES_FROM: u64 = 8;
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
/// model can emit. (The logit soft cap is monotonic: the greedy token needs no cap.)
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
    try_build_step_graph_inner(d, lmax, nch, t, elf_hashes, 1)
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
    try_build_step_graph_inner(d, lmax, nch, t, &[], lanes)
}

fn try_build_step_graph_inner(
    d: &IkDims,
    lmax: u64,
    nch: u64,
    t: u64,
    elf_hashes: &[(String, String)],
    lanes: usize,
) -> Result<NeutralGraph, String> {
    if lanes == 0 {
        return Err("a step of no lanes".into());
    }
    let mut gb = ik_graph_for_ir(
        d,
        format!(
            "g_ik_step{}{}_T{t}_C{nch}_A{}",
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
    let _ = append_ik_head(&mut gb, d, h_final, t);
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

/// Unused state and message slots of a prefill recipe are bound to buffers of their own (a
/// launch refuses one address under two tensors).
const PF_DUMMIES: usize = 8;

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

/// The itemised device memory of a load of `max_ctx` positions with one lane, 8-bit expert banks and no
/// drafter, and its total.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn hbm_plan_report(spec: &ModelSpec, max_ctx: u64) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    use direct::plan::{build_load, Plan, MAX_TILE};
    let d = IkDims::from_spec(spec, MAX_TILE)?;
    let banks = vec![packer::IkExpertFmt::W8; d.n_layers];
    let d = d.with_routed(true, banks).with_pieces();
    let max_ctx = align_up(max_ctx.max(IK_CHUNK), IK_CHUNK);
    let load = Plan { max_ctx, tile: MAX_TILE, attend: u64::MAX, lanes: 1, ..Default::default() };
    build_load(&d, load)?.mem_report(&d, &Default::default())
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

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// A sliding layer reads no KV chunk, so its recipe is one for every bucket.
    #[test]
    fn a_sliding_layers_recipe_does_not_depend_on_the_bucket() {
        let dims = IkDims::from_spec(&mini(), 128).unwrap();
        for t in [1u64, 2, 4, 8, 16, 32, 64] {
            for kind in dims.kinds().into_iter().filter(|k| k.sliding) {
                let graph = |b| try_build_app_graph(&dims, kind, t, 2 * IK_CHUNK, b, &[]).unwrap();
                let one = graph(0);
                for b in [1, 2] {
                    assert_eq!(one.recipe_name(), graph(b).recipe_name());
                    assert_eq!(one.fingerprint("test"), graph(b).fingerprint("test"));
                }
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
        let gb = try_build_step_graph(&d, 8192, 2, 1, &[]).unwrap();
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
        let step = try_build_step_graph(&d, 8192, 2, 1, &[]).unwrap();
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
    }

    #[test]
    fn routed_graphs_have_unique_tensor_names() {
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
        check_unique("step1", try_build_step_graph(&d, 8192, 1, 1, &[]).unwrap());
        check_unique("embed", build_embed_graph(&d, 128, &[]));
        check_unique("final", build_final_graph(&d, 128, &[]));
        check_unique("head", build_head_graph(&d, &[]));
        for k in d.kinds() {
            check_unique(k.tag(), try_build_app_graph(&d, k, 128, 8192, 1, &[]).unwrap());
        }
    }

    #[test]
    fn an_automatic_load_takes_the_routed_experts_where_they_fit() {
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
    }

    #[test]
    fn wide_routed_tiles_run_dense_experts() {
        assert!(!ik_dense_prefill(false, 256));
        assert!(!ik_dense_prefill(true, IK_DENSE_PREFILL_MIN_ROWS - 1));
        assert!(ik_dense_prefill(true, IK_DENSE_PREFILL_MIN_ROWS));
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
        assert!(ik_vocab_ok(10, 10).is_ok() && ik_vocab_ok(12, 10).is_ok());
        assert!(ik_vocab_ok(10, 11).is_err() && ik_vocab_ok(10, 0).is_err());
        // dense extents
        assert_eq!(ikh_stack(2, 3), Some(6));
        assert_eq!(ikh_stack(1 << 33, 1 << 31), None);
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
        assert!(hbm_plan_report(&huge_routed, 8192).is_err());
        let d_routed = IkDims::from_spec(&huge_routed, 64).unwrap();
        assert!(try_build_step_graph(&d_routed, 8192, 2, 1, &[]).is_err());

        // An automatic load takes the dense form.
        assert_eq!(
            ikr_decide_moe(true, IkMoeForm::IkMoeAuto, inkling2_routed_ok(&huge)),
            IkMoeDecision::IkDecDense
        );
    }

    #[test]
    fn fp8_and_kv8_modes_build_valid_graphs() {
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
