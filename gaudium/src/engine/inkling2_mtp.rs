//! The Inkling 2 block drafter (the checkpoint's `mtp.safetensors`) on the card: the speculative
//! drafter of [`Inkling2Engine`]. A child module of `engine::inkling2` (declared there with
//! `#[path]`). A GGUF model reads the same weights from its drafter GGUF file beside it (child
//! module [`gguf`]); the packer reads either through [`MtpSource`].
//!
//! The drafter is a small bidirectional decoder over one block of rows (the anchor, the last
//! committed token, and `block - 1` mask rows at the positions after it), followed by a recurrent
//! head that corrects the mask rows' logits one after another. What it computes and where:
//!
//! - **Context** (one row per committed position, kept between blocks): four hidden states of the
//!   main model at that position (the inputs of three layer applications and the final norm
//!   output) are mixed with softmax weights and normalised once per drafter layer
//!   (`gaudium_ik_dmix`); each layer projects its own keys and values of the row and stores them by
//!   position (`gaudium_ik_dkv`: key norm, rotary position). A layer with a window keeps a ring of
//!   a power-of-two number of slots, the global layer a chunk-major cache of the whole context.
//!   The context recipe runs on the tap tensors a pass of the main model left behind: per prefill
//!   tile, and after every verify pass on the verify's own rows (rows a verify rejected are
//!   written too; they sit at positions at or beyond the next anchor, which no block reads as
//!   context, and are written again when those positions are committed).
//! - **Block** (one recipe per round, after the host has read the verify's tokens): the anchor's
//!   normed embedding and the mask rows through the layers (pre-norm attention over the layer's
//!   context state and the block's own keys, without a causal mask inside the block; SwiGLU), the
//!   final norm, base logits of every row over the main model's unembedding, then the recurrent
//!   head inside the same recipe: per mask row a 256-wide gated state driven by the previously
//!   drafted token's row of `markov_w1`, a latent folded through the unembedding into a vocabulary
//!   bias, and the arg-max. The previous token is a device tensor (the arg-max before it), so the
//!   chain has no host round trip.
//!
//! The drafter only proposes: every emitted token is the verify pass's own.

use super::*;
use crate::safetensors::SafetensorsStore;
use std::borrow::Cow;

// The drafter of a GGUF model: its own GGUF file beside the model (`mtp::gguf`).
#[path = "inkling2_mtp_gguf.rs"]
pub mod gguf;
use crate::engine::fp8_graph::{site_of_cast_scale, ActCalibrator};
use crate::fp8::{cache_load_fp8, cache_store_fp8, quantize_rows_bf16, ActScale};
use crate::model_spec::checked_layers;
use crate::verified::{
    ikf_decide_mtp_head, mtp_ctx_chunks, mtp_ctx_seen, mtp_draft_count, mtp_frnn_row, mtp_ring_ok,
    mtp_ring_slots, mtp_w_cols, mtp_w_rows, IkHeadDecision, IkMtpHeadPrec, MtpW,
};

/// The drafter checkpoint beside the main model's files.
pub const MTP_FILE: &str = "mtp.safetensors";

/// Kernel ELFs of the drafter's graphs (beside the family's own).
pub(super) const MTP_ELFS: &[&str] = &[
    "GAUDIUM_IKDMIX_ELF",
    "GAUDIUM_IKDKV_ELF",
    "GAUDIUM_IKDQPREP_ELF",
    "GAUDIUM_IKDSOFT_ELF",
    "GAUDIUM_IKDCOMB_ELF",
    "GAUDIUM_IKDSWIGLU_ELF",
    "GAUDIUM_IKMSTEP_ELF",
    "GAUDIUM_IKMARGMAX_ELF",
    "GAUDIUM_GARMSNORM_ELF",
];

/// Additional kernel ELFs used by the coupled sampled block drafter graph.
pub(super) const MTP_SAMP_ELFS: &[&str] = &["GAUDIUM_IKMCAP_ELF"];

/// Channels of a head (fixed in the drafter kernels).
pub(super) const DH: u64 = 128;
/// Rows of one level of the rotary tables (`pos = 256 hi + lo`).
const ROPE_LO: u64 = 256;
/// Main-model tensors a drafter graph reads by their own names.
pub(super) const MAIN_SHARED: &[&str] = &["W_head", "embed", "w_embed"];

/// Where the drafter's weights are read from.
#[derive(Debug, Clone, PartialEq)]
pub enum MtpWeights {
    /// `mtp.safetensors` in the checkpoint directory.
    Checkpoint,
    /// A drafter GGUF file beside a GGUF model ([`gguf`]).
    Gguf(std::path::PathBuf),
}

/// The drafter's contract, read from `mtp_config` of the checkpoint's `config.json` (or from a
/// drafter GGUF file's metadata, [`gguf::drafter_config`]).
#[derive(Debug, Clone, PartialEq)]
pub struct MtpConfig {
    pub hid: u64,
    pub nh: u64,
    pub nkv: u64,
    pub ff: u64,
    /// Per layer: attends a window of the context (a ring) instead of all of it.
    pub local: Vec<bool>,
    pub window: u64,
    /// Rows of a block: the anchor and `block - 1` mask rows.
    pub block: u64,
    pub rank: u64,
    pub theta: f64,
    pub eps: f32,
    /// Main-model layer applications whose input feeds the context; the application count itself
    /// names the final norm output.
    pub taps: Vec<u64>,
    pub weights: MtpWeights,
}

impl MtpConfig {
    /// Reads `mtp_config` from the text of a `config.json`.
    pub fn from_config_json(text: &str) -> Result<Self, String> {
        let bad = |what: &str| format!("Inkling 2 drafter: mtp_config: {what}");
        let root = parse_json(text).map_err(|e| bad(&format!("config.json: {e:?}")))?;
        let m = root
            .get("mtp_config")
            .ok_or_else(|| bad("config.json has no mtp_config"))?;
        let num = |k: &str| m.get(k).and_then(JsonValue::as_u64);
        let need = |k: &str| num(k).ok_or_else(|| bad(&format!("no {k}")));
        let n_layers = checked_layers("num_hidden_layers", need("num_hidden_layers")?).map_err(|e| bad(&e))?;
        let list = |k: &str| -> Result<Vec<u64>, String> {
            Ok(m.get(k)
                .and_then(JsonValue::as_array)
                .ok_or_else(|| bad(&format!("no {k}")))?
                .iter()
                .filter_map(JsonValue::as_u64)
                .collect())
        };
        let local_ids = list("local_layer_ids")?;
        let kind = m
            .get("markov_head_type")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        if kind != "rnn_hidden" {
            return Err(bad(&format!(
                "markov_head_type \"{kind}\" (rnn_hidden is built)"
            )));
        }
        for flag in ["q_bias", "o_bias"] {
            if m.get(flag).and_then(JsonValue::as_bool).unwrap_or(false) {
                return Err(bad(&format!(
                    "{flag} is set (the drafter is built without biases)"
                )));
            }
        }
        if num("head_dim") != Some(DH) {
            return Err(bad("head_dim must be 128 (fixed in the drafter kernels)"));
        }
        Self {
            hid: need("hidden_size")?,
            nh: need("num_attention_heads")?,
            nkv: need("num_key_value_heads")?,
            ff: need("intermediate_size")?,
            local: (0..n_layers).map(|l| local_ids.contains(&l)).collect(),
            window: need("sliding_window_size")?,
            block: need("block_size")?,
            rank: need("markov_rank")?,
            theta: m
                .get("rope_theta")
                .and_then(JsonValue::as_f64)
                .ok_or_else(|| bad("no rope_theta"))?,
            eps: m
                .get("rms_norm_eps")
                .and_then(JsonValue::as_f64)
                .unwrap_or(1e-6) as f32,
            taps: list("target_layer_ids")?,
            weights: MtpWeights::Checkpoint,
        }
        .validate()
        .map_err(|e| bad(&e))
    }

    /// The limits of the drafter kernels, whichever file the contract was read from.
    pub fn validate(self) -> Result<Self, String> {
        let c = self;
        let bad = |what: &str| what.to_string();
        // sizes are capped before any product of them is formed (`mtp_w_rows` / `mtp_w_cols`
        // multiply them unchecked): an absurd file is refused, never a Nat overflow (#157)
        if let Some(why) = mtp_size_refusal(&c) {
            return Err(why);
        }
        if c.hid == 0 || c.hid % 128 != 0 || c.ff == 0 || c.ff % 128 != 0 {
            return Err(bad(
                "hidden_size / intermediate_size must be whole blocks of 128",
            ));
        }
        if c.nkv == 0 || c.nh == 0 || c.nh % c.nkv != 0 {
            return Err(bad(
                "heads must be a whole number of query heads per key / value head",
            ));
        }
        if c.rank == 0 || c.rank % 128 != 0 {
            return Err(bad("markov_rank must be whole blocks of 128"));
        }
        if !(2..=64).contains(&c.block) {
            return Err(bad(&format!("block_size {} (2..=64)", c.block)));
        }
        if c.local.is_empty() || c.taps.len() != 4 {
            return Err(bad(
                "the drafter needs layers and exactly four target_layer_ids",
            ));
        }
        if c.local.iter().any(|&l| l) && c.window == 0 {
            return Err(bad("a windowed layer needs sliding_window_size > 0"));
        }
        Ok(c)
    }

    /// Where each of the four taps is in the main model's passes.
    pub fn check_target(&self, d: &IkDims) -> Result<[MtpTap; 4], String> {
        if self.hid != d.hid {
            return Err(format!(
                "Inkling 2 drafter: hidden size {} is not the model's {}",
                self.hid, d.hid
            ));
        }
        if d.n_apps != d.apps.len() {
            return Err(
                "Inkling 2 drafter: needs every layer application (GAUDIUM_IK_APPS cuts them)"
                    .into(),
            );
        }
        let mut out = [MtpTap::Final; 4];
        for (o, &a) in out.iter_mut().zip(&self.taps) {
            *o = if (a as usize) < d.apps.len() {
                MtpTap::Source(d.wires[a as usize].x_in)
            } else if a as usize == d.apps.len() {
                MtpTap::Final
            } else {
                return Err(format!(
                    "Inkling 2 drafter: target_layer_ids names application {a} of {}",
                    d.apps.len()
                ));
            };
        }
        Ok(out)
    }
}

/// Largest hidden, feed-forward and Markov width, and largest head count, a drafter file may
/// state: far beyond any drafter built, and small enough that every weight's element count and
/// byte size fit in u64 (`2 * MTP_DIM_MAX * MTP_DIM_MAX * 2` bytes at most).
const MTP_DIM_MAX: u64 = 1 << 20;
const MTP_HEADS_MAX: u64 = 1 << 12;

/// Why a drafter's sizes are past the caps, if they are.
// TODO(rusty-bends-overhaul): None => every mtp_w_rows * mtp_w_cols * 2 fits u64.
fn mtp_size_refusal(c: &MtpConfig) -> Option<String> {
    let dims = [("hidden_size", c.hid), ("intermediate_size", c.ff), ("markov_rank", c.rank)];
    if let Some((k, v)) = dims.into_iter().find(|&(_, v)| v > MTP_DIM_MAX) {
        return Some(format!("{k} {v} is past the drafter limit {MTP_DIM_MAX}"));
    }
    let heads = [("num_attention_heads", c.nh), ("num_key_value_heads", c.nkv)];
    if let Some((k, v)) = heads.into_iter().find(|&(_, v)| v > MTP_HEADS_MAX) {
        return Some(format!("{k} {v} is past the drafter limit {MTP_HEADS_MAX}"));
    }
    None
}

/// One of the main model's states the drafter's context is computed from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpTap {
    /// A source of the wiring (the input of a layer application).
    Source(usize),
    /// The final norm output.
    Final,
}

impl MtpTap {
    /// The decode step's tensor that holds this tap.
    pub(super) fn step_name(self) -> String {
        match self {
            MtpTap::Source(0) => "x0".into(),
            MtpTap::Source(s) => format!("A{}_out", s - 1),
            MtpTap::Final => "h_final".into(),
        }
    }
}

/// The drafter's geometry in one engine configuration.
#[derive(Debug, Clone)]
pub struct MtpGeom {
    pub c: MtpConfig,
    /// Slots of a windowed layer's context ring.
    pub ring: u64,
    /// Rows of the widest context pass (a prefill tile or a verify pass).
    pub ctx_rows: u64,
    pub max_ctx: u64,
    /// Rows of one chunk of the global layers' caches, as the main model's.
    pub chunk: u64,
    pub max_chunks: u64,
    /// The values are kept as the Direct backend's model keeps its own ([`value_rows`]), but for
    /// those of a longer ring ([`Self::heads_in_a_row`]).
    pub wide: bool,
    /// The block ends with the ids of the pass that checks it, `ids {block}`: the anchor and the
    /// drafts, instead of `mt_drafts {1, block - 1}`.
    pub checks: bool,
    /// Rows of the coarse rotary table.
    pub rope_hi: u64,
    pub vocab_in: u64,
    pub vocab_out: u64,
    pub vocab_pad: u64,
    pub logit_softcap: f32,
    /// Quantize drafter attention/MLP weights (`mtw_L*_*`) in `fp8_143` (`--draft-fp8`).
    pub fp8_layers: bool,
    /// Quantize drafter vocabulary head in `fp8_143` (`mtw_W_head`) instead of sharing BF16 `W_head`.
    pub fp8_head: bool,
}

impl MtpGeom {
    /// Whether a row of a state of `slots` values holds every head. A product that heads share sums over
    /// one page of keys at most, and a ring is one product: the heads of a longer one keep their own rows.
    // TODO(rusty-bends-overhaul): the values of a layer are written and read in the same one of the two orders.
    fn heads_in_a_row(&self, slots: u64) -> bool {
        self.wide && slots <= PAGE
    }

    pub fn new(c: MtpConfig, d: &IkDims, max_ctx: u64, ctx_rows: u64) -> Result<Self, String> {
        // `None`: the window (read from the drafter's file) and the pass overflow u64 together
        let ring = mtp_ring_slots(c.window, ctx_rows)
            .filter(|&r| mtp_ring_ok(r, c.window, ctx_rows))
            .ok_or_else(|| {
                format!(
                    "Inkling 2 drafter: no context ring holds a window of {} beside passes of {ctx_rows} rows",
                    c.window
                )
            })?;
        // positions the block rows can reach: the context and one block past it
        let max_pos = max_ctx + c.block;
        Ok(Self {
            ring,
            ctx_rows,
            max_ctx,
            chunk: d.chunk,
            max_chunks: max_ctx.div_ceil(d.chunk),
            wide: d.pieced,
            checks: false,
            rope_hi: max_pos / ROPE_LO + 2,
            vocab_in: d.vocab_in,
            vocab_out: d.vocab_out,
            vocab_pad: d.vocab_pad,
            logit_softcap: d.logit_softcap,
            fp8_layers: false,
            fp8_head: false,
            c,
        })
    }

    pub fn with_fp8(mut self, layers: bool, head: bool) -> Self {
        self.fp8_layers = layers;
        let head_req = if head {
            IkMtpHeadPrec::IkMtpHeadFp8
        } else {
            IkMtpHeadPrec::IkMtpHeadBf16
        };
        self.fp8_head = matches!(
            ikf_decide_mtp_head(layers, false, head_req),
            IkHeadDecision::IkHeadFp8
        );
        self
    }

    /// `(rows, cols)` of a layer's linear weight `w` (verified: `mtp_w_rows`, `mtp_w_cols`).
    pub(super) fn w_shape(&self, w: MtpW) -> (u64, u64) {
        let c = &self.c;
        (
            mtp_w_rows(w, c.hid, c.nh, c.nkv, c.ff),
            mtp_w_cols(w, c.hid, c.nh, c.nkv, c.ff),
        )
    }

    pub(super) fn gq(&self) -> u64 {
        self.c.nh / self.c.nkv
    }

    /// Drafts one block yields for a verify pass of `k` drafts.
    pub fn drafts(&self, k: u64) -> u64 {
        mtp_draft_count(self.c.block, k)
    }
}

// ============================================================================
// Graph builders (host-testable without the card)
// ============================================================================

pub(super) fn rope(gb: &mut NeutralGraph, g: &MtpGeom) -> (TensorId, TensorId) {
    let f = SynDataType::Float;
    (
        gb.get_or_add_persistent_tensor("mtw_rope_hi", f, &[DH, 2, g.rope_hi]),
        gb.get_or_add_persistent_tensor("mtw_rope_lo", f, &[DH, 2, ROPE_LO]),
    )
}

/// A layer's context keys / values (of the stream `place`): a ring of `ring` slots, or the cache's first `nch` chunks.
fn state(gb: &mut NeutralGraph, g: &MtpGeom, l: usize, nch: u64, place: &str) -> (TensorId, TensorId, u64, u64) {
    let (c, b, nx) = if g.c.local[l] {
        (g.ring, g.c.nkv, 1)
    } else {
        (g.chunk, g.c.nkv * nch, nch)
    };
    let dims = [DH, c, b];
    let values = if g.heads_in_a_row(c) { [DH * g.c.nkv, c, nx] } else { dims };
    (
        gb.get_or_add_persistent_tensor(format!("{place}mts_L{l}_k"), SynDataType::Bf16, &dims),
        gb.get_or_add_persistent_tensor(format!("{place}mts_L{l}_v"), SynDataType::Bf16, &values),
        c,
        nx,
    )
}

pub(super) fn rms_as(
    gb: &mut NeutralGraph,
    x: TensorId,
    w: &str,
    y: &str,
    hid: u64,
    t: u64,
    eps: f32,
    persistent: bool,
) -> TensorId {
    let w = gb.get_or_add_persistent_tensor(w, SynDataType::Bf16, &[hid]);
    let out = if persistent {
        gb.add_persistent_tensor(y, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(y, SynDataType::Bf16, &[hid, t])
    };
    gb.add_node(
        "gaudium_ga_rmsnorm",
        format!("{y}_norm"),
        &[x, w],
        &[out],
        &eps.to_le_bytes(),
    );
    out
}

fn rms(
    gb: &mut NeutralGraph,
    x: TensorId,
    w: &str,
    y: &str,
    hid: u64,
    t: u64,
    eps: f32,
) -> TensorId {
    rms_as(gb, x, w, y, hid, t, eps, true)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn mtp_linear_as(
    gb: &mut NeutralGraph,
    use_fp8: bool,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
    persistent: bool,
) -> TensorId {
    match (use_fp8, persistent) {
        (true, true) => crate::engine::fp8_graph::add_linear_fp8(gb, x, w_name, k, n, t, y_name),
        (true, false) => {
            crate::engine::fp8_graph::add_linear_fp8_interm(gb, x, w_name, k, n, t, y_name)
        }
        (false, true) => ik_linear(gb, x, w_name, k, n, t, y_name),
        (false, false) => ik_linear_as(gb, x, w_name, k, n, t, y_name, false),
    }
}

fn mtp_linear(
    gb: &mut NeutralGraph,
    use_fp8: bool,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
) -> TensorId {
    mtp_linear_as(gb, use_fp8, x, w_name, k, n, t, y_name, true)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn layer_linear_as(
    gb: &mut NeutralGraph,
    g: &MtpGeom,
    x: TensorId,
    w_name: &str,
    w: MtpW,
    t: u64,
    y_name: &str,
    persistent: bool,
) -> TensorId {
    let (n, k) = g.w_shape(w);
    mtp_linear_as(gb, g.fp8_layers, x, w_name, k, n, t, y_name, persistent)
}

/// The linear of a layer's weight `w` over `t` rows, in the drafter layers' precision.
fn layer_linear(
    gb: &mut NeutralGraph,
    g: &MtpGeom,
    x: TensorId,
    w_name: &str,
    w: MtpW,
    t: u64,
    y_name: &str,
) -> TensorId {
    layer_linear_as(gb, g, x, w_name, w, t, y_name, true)
}

/// Neutral context graph `g_ikd_ctx_T{t}`.
pub(crate) fn build_ctx_graph_ir(g: &MtpGeom, t: u64, elf_hashes: &[(String, String)]) -> NeutralGraph {
    let c = &g.c;
    let bf = SynDataType::Bf16;
    let mut gb = ik_graph_ir(
        format!(
            "g_ikd_ctx{}_T{t}_C{}_R{}",
            if g.fp8_layers { "_F8" } else { "" },
            g.max_chunks,
            g.ring
        ),
        elf_hashes,
    );
    gb.set_fp8_weights(g.fp8_layers);
    gb.set_noreuse(g.fp8_layers);
    let taps: Vec<TensorId> = (0..4)
        .map(|j| gb.add_persistent_tensor(format!("mti_tap{j}"), bf, &[c.hid, t]))
        .collect();
    let cur = gb.add_persistent_tensor("mti_ccur", SynDataType::Int32, &[1]);
    let w = gb.get_or_add_persistent_tensor("mtw_wmix", bf, &[c.hid, 4]);
    let alpha = gb.get_or_add_persistent_tensor("mtw_alpha", SynDataType::Float, &[16]);
    let mixes: Vec<TensorId> = (0..4)
        .map(|l| gb.add_persistent_tensor(format!("mt_c{l}"), bf, &[c.hid, t]))
        .collect();
    gb.add_node(
        "gaudium_ik_dmix",
        "mt_mix",
        &[taps[0], taps[1], taps[2], taps[3], w, alpha],
        &mixes,
        &u32_params(&[f32_bits(c.eps)]),
    );
    let (hi, lo) = rope(&mut gb, g);
    for l in 0..c.local.len() {
        let kv = layer_linear(
            &mut gb,
            g,
            mixes[l.min(2)],
            &format!("mtw_L{l}_Wkvc"),
            MtpW::MtpWkv,
            t,
            &format!("mt_ckv{l}"),
        );
        let kn = gb.get_or_add_persistent_tensor(format!("mtw_L{l}_knc"), bf, &[DH]);
        let (ks, vs, _, _) = state(&mut gb, g, l, g.max_chunks, "");
        gb.add_node(
            "gaudium_ik_dkv",
            format!("mt_kv{l}"),
            &[kv, kn, hi, lo, cur],
            &[ks, vs],
            &u32_params(&[u32::from(c.local[l]), f32_bits(c.eps)]),
        );
    }
    gb
}

/// Context recipe `g_ikd_ctx_T{t}`: the four taps `mti_tap0..3 {hid, t}` of rows at positions
/// `mti_ccur + row` -> every layer's context keys / values, and the Markov head's mixes `mt_c3`.
pub fn build_ctx_graph(g: &MtpGeom, t: u64, elf_hashes: &[(String, String)]) -> GraphBuilder {
    build_ctx_graph_ir(g, t, elf_hashes).into()
}

/// The attention of lane `j` of `lanes`: the `block` rows of its queries `q` and keys and values `kv`
/// over its context and themselves -> `{heads, block}`.
#[allow(clippy::too_many_arguments)]
fn append_attention(gb: &mut NeutralGraph, g: &MtpGeom, q: TensorId, kv: TensorId, l: usize, nch: u64, ctl: TensorId, lanes: usize, j: usize) -> TensorId {
    let c = &g.c;
    let (bf, f32t) = (SynDataType::Bf16, SynDataType::Float);
    let t = c.block;
    let p = ik_lane_pfx(lanes, j, &format!("mt_L{l}_"));
    let (hi, lo) = rope(gb, g);
    let (ks, vs, cs, nx) = state(gb, g, l, nch, &ik_lane_pfx(lanes, j, ""));
    let r = g.gq() * t;
    let qn = gb.get_or_add_persistent_tensor(format!("mtw_L{l}_qn"), bf, &[DH]);
    let kn = gb.get_or_add_persistent_tensor(format!("mtw_L{l}_kn"), bf, &[DH]);
    let qb = gb.add_persistent_tensor(format!("{p}qb"), bf, &[DH, r, c.nkv * nx]);
    let qbb = gb.add_persistent_tensor(format!("{p}qbb"), bf, &[DH, r, c.nkv]);
    let kb = gb.add_persistent_tensor(format!("{p}kb"), bf, &[DH, 128, c.nkv]);
    let vb = gb.add_persistent_tensor(format!("{p}vb"), bf, &[DH, 128, c.nkv]);
    gb.add_node(
        "gaudium_ik_dqprep",
        format!("{p}qprep"),
        &[q, kv, qn, kn, hi, lo, ctl],
        &[qb, qbb, kb, vb],
        &u32_params(&[f32_bits(c.eps)]),
    );
    let sc = gb.add_persistent_tensor(format!("{p}sc"), f32t, &[cs, r, c.nkv * nx]);
    gb.op_batch_gemm(format!("{p}qk_ctx"), qb, ks, sc, false, true);
    let sb = gb.add_persistent_tensor(format!("{p}sb"), f32t, &[128, r, c.nkv]);
    gb.op_batch_gemm(format!("{p}qk_blk"), qbb, kb, sb, false, true);
    let pc = gb.add_persistent_tensor(format!("{p}Pc"), bf, &[cs, r, c.nkv * nx]);
    let pb = gb.add_persistent_tensor(format!("{p}Pb"), bf, &[128, r, c.nkv]);
    let st = gb.add_persistent_tensor(format!("{p}st"), f32t, &[64, 2, r, c.nkv * (nx + 1)]);
    // how many context positions the rows see comes from the host (`ctl[1 + local]`)
    gb.add_node(
        "gaudium_ik_dsoft",
        format!("{p}softmax"),
        &[sc, sb, ctl],
        &[pc, pb, st],
        &u32_params(&[
            t as u32,
            u32::from(c.local[l]),
            u32::from(c.local[l]),
            f32_bits((DH as f32).powf(-0.5)),
        ]),
    );
    let aoc = if g.heads_in_a_row(cs) {
        let of = value_rows(c.nkv, g.gq());
        append_ik_values(gb, of, [&format!("{p}pv_ctx"), &format!("{p}aoc")], [pc, vs], t, c.nkv * nx).expect("a block of a few rows")
    } else {
        let aoc = gb.add_persistent_tensor(format!("{p}aoc"), f32t, &[DH, r, c.nkv * nx]);
        gb.op_batch_gemm(format!("{p}pv_ctx"), pc, vs, aoc, false, false);
        aoc
    };
    let aob = gb.add_persistent_tensor(format!("{p}aob"), f32t, &[DH, r, c.nkv]);
    gb.op_batch_gemm(format!("{p}pv_blk"), pb, vb, aob, false, false);
    let core = ik_lane_part(gb, lanes, &format!("{p}core"), bf, &[g.w_shape(MtpW::MtpWo).1, t]);
    gb.add_node(
        "gaudium_ik_dcomb",
        format!("{p}comb"),
        &[aoc, aob, st],
        &[core],
        &u32_params(&[t as u32]),
    );
    core
}

/// One drafter layer over the block rows at positions `ctl[0] + row`.
fn append_layer(
    gb: &mut NeutralGraph,
    g: &MtpGeom,
    x: TensorId,
    l: usize,
    nch: u64,
    ctls: &[TensorId],
) -> TensorId {
    let c = &g.c;
    let bf = SynDataType::Bf16;
    let lanes = ctls.len();
    // the rows of a block, and of all lanes
    let (own, t) = (c.block, c.block * lanes as u64);
    let p = format!("mt_L{l}_");
    let a = rms(
        gb,
        x,
        &format!("mtw_L{l}_win"),
        &format!("{p}a"),
        c.hid,
        t,
        c.eps,
    );
    let q = layer_linear(
        gb,
        g,
        a,
        &format!("mtw_L{l}_Wq"),
        MtpW::MtpWq,
        t,
        &format!("{p}q"),
    );
    let kv = layer_linear(
        gb,
        g,
        a,
        &format!("mtw_L{l}_Wkv"),
        MtpW::MtpWkv,
        t,
        &format!("{p}kv"),
    );
    let (heads, kvw) = (g.w_shape(MtpW::MtpWo).1, g.w_shape(MtpW::MtpWkv).0);
    let qs = ik_lane_rows(gb, q, bf, heads, own, lanes, &format!("{p}q"));
    let kvs = ik_lane_rows(gb, kv, bf, kvw, own, lanes, &format!("{p}kv"));
    let cores: Vec<TensorId> = (0..lanes).map(|j| append_attention(gb, g, qs[j], kvs[j], l, nch, ctls[j], lanes, j)).collect();
    let core = ik_lanes_joined(gb, &cores, bf, heads, t, &format!("{p}core"));
    let o = layer_linear(
        gb,
        g,
        core,
        &format!("mtw_L{l}_Wo"),
        MtpW::MtpWo,
        t,
        &format!("{p}o"),
    );
    let h1 = gb.add_persistent_tensor(format!("{p}h1"), bf, &[c.hid, t]);
    gb.op_add_bf16(format!("{p}res1"), x, o, h1);
    let b = rms(
        gb,
        h1,
        &format!("mtw_L{l}_wpost"),
        &format!("{p}b"),
        c.hid,
        t,
        c.eps,
    );
    let gu = layer_linear(
        gb,
        g,
        b,
        &format!("mtw_L{l}_Wgu"),
        MtpW::MtpWgu,
        t,
        &format!("{p}gu"),
    );
    let act = gb.add_persistent_tensor(
        format!("{p}act"),
        bf,
        &[g.w_shape(MtpW::MtpWd).1, t],
    );
    gb.add_node(
        "gaudium_ik_dswiglu",
        format!("{p}swiglu"),
        &[gu],
        &[act],
        &[],
    );
    let m = layer_linear(
        gb,
        g,
        act,
        &format!("mtw_L{l}_Wd"),
        MtpW::MtpWd,
        t,
        &format!("{p}m"),
    );
    let out = gb.add_persistent_tensor(format!("{p}out"), bf, &[c.hid, t]);
    gb.op_add_bf16(format!("{p}res2"), h1, m, out);
    out
}

/// Block recipe `g_ikd_blk_B{block}_C{nch}_R{ring}_X{ctx_rows}`: the anchor `mt_anchor` at
/// position `mt_ctl[0]`, the numbers of context positions the layers see in `mt_ctl[1]`
/// (global) and `mt_ctl[2]` (windowed) (the global layer reads `nch` chunks of its cache), the
/// Markov context from column `mt_fidx` of `mt_c3` -> `mt_drafts {1, block - 1}`.
pub fn build_block_graph(g: &MtpGeom, nch: u64, elf_hashes: &[(String, String)]) -> GraphBuilder {
    build_block_graph_inner(g, nch, elf_hashes, false, g.c.block - 1, 1).into()
}

/// [`build_block_graph`] up to its first `drafts` drafts: each takes a pass of the Markov head, and a
/// step that checks fewer needs no more. The drafts there are stay the same. Of `lanes` streams each has
/// its own words, states and drafts, named with its place (`s0_ids`); the rows of the other tensors are
/// the streams' behind one another, so the matrix products read their weights once for all.
// TODO(rusty-bends-overhaul): 1 <= drafts < block, and draft i depends on none behind it.
pub fn build_short_block_graph(g: &MtpGeom, nch: u64, drafts: u64, lanes: usize) -> NeutralGraph {
    build_block_graph_inner(g, nch, &[], false, drafts, lanes)
}

/// Coupled sampled variant `g_ikd_sblk_B{block}_...`: adds the head bias and softcap on card and
/// draws each draft with the shared sampler parameters (`samp_f`/`samp_i`/`samp_rsel`) at
/// position `mt_ctl[0] + (i - 1)` with `role = 1`.
pub fn build_block_graph_samp(
    g: &MtpGeom,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_block_graph_inner(g, nch, elf_hashes, true, g.c.block - 1, 1).into()
}

fn build_block_graph_inner(
    g: &MtpGeom,
    nch: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
    drafts_made: u64,
    lanes: usize,
) -> NeutralGraph {
    let c = &g.c;
    let (bf, i32t) = (SynDataType::Bf16, SynDataType::Int32);
    let b = c.block;
    // the rows of all lanes
    let all = b * lanes as u64;
    let pfx = |j: usize, name: &str| ik_lane_pfx(lanes, j, name);
    let mut gb = ik_graph_ir(
        format!(
            "g_ikd_{}{}_B{b}_C{nch}_R{}_X{}{}",
            if sampled { "sblk" } else { "blk" },
            match (g.fp8_layers, g.fp8_head) {
                (true, true) => "_F8LH",
                (true, false) => "_F8L",
                _ => "",
            },
            g.ring,
            g.ctx_rows,
            if lanes > 1 { format!("_S{lanes}") } else { String::new() }
        ),
        elf_hashes,
    );
    let any_fp8 = g.fp8_layers || g.fp8_head;
    gb.set_fp8_weights(any_fp8);
    gb.set_noreuse(any_fp8);
    // The rows of each stream the drafts come from: `used` from row `skip` on. (A whole block of one
    // stream scores the anchor's row too.)
    let made = drafts_made.min(b - 1);
    let (skip, used) = if lanes == 1 && made == b - 1 { (0, b) } else { (1, made) };
    let host = |gb: &mut NeutralGraph, name: &str, n: u64| -> Vec<TensorId> { (0..lanes).map(|j| gb.add_persistent_tensor(pfx(j, name), i32t, &[n])).collect() };
    let anchors = host(&mut gb, "mt_anchor", 1);
    let fidx = host(&mut gb, "mt_fidx", used);
    let ctls = host(&mut gb, "mt_ctl", 8);
    // the anchor's normed embedding, then the mask rows
    let table = gb.get_or_add_persistent_tensor("embed", bf, &[c.hid, g.vocab_in]);
    let mask = gb.get_or_add_persistent_tensor("mtw_mask", bf, &[c.hid, b - 1]);
    let mut xs = Vec::with_capacity(lanes);
    for (j, &anchor) in anchors.iter().enumerate() {
        let e0 = gb.add_persistent_tensor(pfx(j, "mt_e0"), bf, &[c.hid, 1]);
        gb.op_gather_bf16(pfx(j, "mt_embed"), table, anchor, e0, 1);
        let x0 = rms(&mut gb, e0, "w_embed", &pfx(j, "mt_x0"), c.hid, 1, c.eps);
        let x = ik_lane_part(&mut gb, lanes, &pfx(j, "mt_x"), bf, &[c.hid, b]);
        gb.op_concat(pfx(j, "mt_block_in"), &[x0, mask], x, 1);
        xs.push(x);
    }
    let mut x = ik_lanes_joined(&mut gb, &xs, bf, c.hid, all, "mt_x");
    for l in 0..c.local.len() {
        x = append_layer(&mut gb, g, x, l, nch, &ctls);
    }
    let scored = used * lanes as u64;
    let z = if used == b {
        rms(&mut gb, x, "mtw_norm", "mt_z", c.hid, b, c.eps)
    } else {
        let mut zs = Vec::with_capacity(lanes);
        for (j, own) in ik_lane_rows(&mut gb, x, bf, c.hid, b, lanes, "mt_x_last").into_iter().enumerate() {
            let at = pfx(j, "mt_x_used");
            let parts: Vec<TensorId> = [skip, used, b - skip - used].iter().enumerate().filter(|p| *p.1 > 0).map(|(i, &n)| gb.add_intermediate(format!("{at}{i}"), bf, &[c.hid, n])).collect();
            gb.op_split(format!("{at}_split"), own, &parts, 1);
            zs.push(rms_as(&mut gb, parts[1], "mtw_norm", &pfx(j, "mt_z"), c.hid, used, c.eps, lanes == 1));
        }
        ik_lanes_joined(&mut gb, &zs, bf, c.hid, scored, "mt_z")
    };
    let logits = mtp_linear(
        &mut gb,
        g.fp8_head,
        z,
        if g.fp8_head { "mtw_W_head" } else { "W_head" },
        c.hid,
        g.vocab_pad,
        scored,
        "mt_logits",
    );
    // the Markov head's context row, beside every block row
    let mut fbs = Vec::with_capacity(lanes);
    for (j, &fidx) in fidx.iter().enumerate() {
        let c3 = gb.get_or_add_persistent_tensor(pfx(j, "mt_c3"), bf, &[c.hid, g.ctx_rows]);
        let fb = ik_lane_part(&mut gb, lanes, &pfx(j, "mt_fb"), bf, &[c.hid, used]);
        gb.op_gather_bf16(pfx(j, "mt_frnn"), c3, fidx, fb, 1);
        fbs.push(fb);
    }
    let fb = ik_lanes_joined(&mut gb, &fbs, bf, c.hid, scored, "mt_fb");
    let zf = gb.add_persistent_tensor("mt_zf", bf, &[2 * c.hid, scored]);
    gb.op_concat("mt_zf_cat", &[z, fb], zf, 0);
    let rk = c.rank;
    let ctxp = ik_linear_f32(&mut gb, zf, "mtw_Wzf", 2 * c.hid, 3 * rk, scored, "mt_ctxp");
    let rb = gb.get_or_add_persistent_tensor("mtw_rnnb", SynDataType::Float, &[3 * rk]);
    let w1 = gb.get_or_add_persistent_tensor("mtw_w1", bf, &[rk, g.vocab_in]);
    let bfold = gb.get_or_add_persistent_tensor("mtw_bf", bf, &[g.vocab_pad]);
    let zero = gb.get_or_add_persistent_tensor("mtw_zero", bf, &[rk, 1]);
    let (mut s, mut prev) = (vec![zero; lanes], anchors.clone());
    let mut drafts = vec![Vec::new(); lanes];
    let n = lanes as u64;
    for i in 1..=made {
        let mut sws = Vec::with_capacity(lanes);
        for j in 0..lanes {
            let w1p = gb.add_persistent_tensor(pfx(j, &format!("mt_w1p{i}")), bf, &[rk, 1]);
            gb.op_gather_bf16(pfx(j, &format!("mt_w1g{i}")), w1, prev[j], w1p, 1);
            let sw = ik_lane_part(&mut gb, lanes, &pfx(j, &format!("mt_sw{i}")), bf, &[2 * rk, 1]);
            gb.op_concat(pfx(j, &format!("mt_sw_cat{i}")), &[s[j], w1p], sw, 0);
            sws.push(sw);
        }
        let sw = ik_lanes_joined(&mut gb, &sws, bf, 2 * rk, n, &format!("mt_sw{i}"));
        let swp = ik_linear_f32(&mut gb, sw, "mtw_Wsw", 2 * rk, 3 * rk, n, &format!("mt_swp{i}"));
        let swps = ik_lane_rows(&mut gb, swp, SynDataType::Float, 3 * rk, 1, lanes, &format!("mt_swp{i}"));
        let mut lats = Vec::with_capacity(lanes);
        for j in 0..lanes {
            let sn = gb.add_persistent_tensor(pfx(j, &format!("mt_s{i}")), bf, &[rk, 1]);
            let lat = ik_lane_part(&mut gb, lanes, &pfx(j, &format!("mt_lat{i}")), bf, &[rk, 1]);
            let row = j as u64 * used + i - skip;
            gb.add_node("gaudium_ik_mstep", pfx(j, &format!("mt_step{i}")), &[ctxp, swps[j], rb, s[j]], &[sn, lat], &u32_params(&[row as u32]));
            s[j] = sn;
            lats.push(lat);
        }
        let lat = ik_lanes_joined(&mut gb, &lats, bf, rk, n, &format!("mt_lat{i}"));
        let bias = ik_linear(&mut gb, lat, "mtw_fold", rk, g.vocab_pad, n, &format!("mt_bias{i}"));
        let biases = ik_lane_rows(&mut gb, bias, bf, g.vocab_pad, 1, lanes, &format!("mt_bias{i}"));
        for j in 0..lanes {
            let di = gb.add_persistent_tensor(pfx(j, &format!("mt_d{i}")), i32t, &[1, 1]);
            let row = (j as u64 * used + i - skip) as u32;
            if sampled {
                let cap_l = gb.add_intermediate(format!("mt_cap{i}"), bf, &[g.vocab_pad, 1]);
                gb.add_node(
                    "gaudium_ik_mcap",
                    format!("mt_mcap{i}"),
                    &[logits, biases[j], bfold],
                    &[cap_l],
                    &u32_params(&[row, g.vocab_out as u32, f32_bits(g.logit_softcap)]),
                );
                let at = crate::engine::sampler::SamplerAt {
                    base: ctls[j],
                    off: (i - 1) as u32,
                    role: 1,
                };
                let _ = crate::engine::sampler::append_sampler_as(
                    &mut gb,
                    cap_l,
                    g.vocab_pad,
                    1,
                    &at,
                    &format!("mt_ds{i}"),
                    crate::engine::sampler::SAMP_F,
                    crate::engine::sampler::SAMP_I,
                    Some(di),
                );
            } else {
                gb.add_node(
                    "gaudium_ik_margmax",
                    pfx(j, &format!("mt_argmax{i}")),
                    &[logits, biases[j], bfold],
                    &[di],
                    &u32_params(&[row, g.vocab_out as u32]),
                );
            }
            prev[j] = ik_view(&mut gb, di, &pfx(j, &format!("mt_dv{i}")), i32t, &[1]);
            drafts[j].push(di);
        }
    }
    if g.checks {
        for (j, mut made) in drafts.into_iter().enumerate() {
            // (the kernel joins a whole block: the last draft stands for those not made)
            made.resize(b as usize - 1, prev[j]);
            let ids = gb.add_persistent_tensor(pfx(j, "ids"), i32t, &[b]);
            gb.op_concat(pfx(j, "mt_ids_cat"), &[&[anchors[j]][..], &made].concat(), ids, 1);
        }
        return gb;
    }
    let out = gb.add_persistent_tensor("mt_drafts", i32t, &[1, b - 1]);
    gb.op_concat("mt_drafts_cat", &drafts[0], out, 1);
    gb
}

/// One-off recipe `g_ikd_fold`: the recurrent head's latent map folded through the main model's
/// unembedding, `mtw_fold = unembed . hidden_out.W` `{rank, vocab_pad}` and
/// `mtw_bf = unembed . hidden_out.b` (run once at load, on the card).
pub fn build_fold_graph(g: &MtpGeom, elf_hashes: &[(String, String)]) -> GraphBuilder {
    let c = &g.c;
    let mut gb = ik_graph(format!("g_ikd_fold_V{}", g.vocab_pad), elf_hashes);
    let u = gb.get_or_add_persistent_tensor("W_head", SynDataType::Bf16, &[c.hid, g.vocab_pad]);
    let _ = ik_linear(
        &mut gb,
        u,
        "mtw_howT",
        c.hid,
        c.rank,
        g.vocab_pad,
        "mtw_fold",
    );
    let _ = ik_linear(&mut gb, u, "mtw_hob", c.hid, 1, g.vocab_pad, "mtw_bf");
    gb
}

// ============================================================================
// Tensor roles and the memory plan
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Weight,
    State,
    /// Bound at launch to buffers of the main model.
    External,
    Act,
}

fn role(name: &str) -> Role {
    if name.starts_with("mtw_") || name.ends_with("_cs") || name.ends_with("_sa") {
        Role::Weight
    } else if name.starts_with("mts_") {
        Role::State
    } else if name.starts_with("mti_")
        || MAIN_SHARED.contains(&name)
        || crate::engine::sampler::is_sampler_param(name)
    {
        Role::External
    } else {
        Role::Act
    }
}

/// Weights the card computes at load instead of the host (unless the source stores them).
fn computed(name: &str) -> bool {
    matches!(name, "mtw_fold" | "mtw_bf")
}

/// The inputs of the on-card fold (unused when the source stores the fold).
fn fold_input(name: &str) -> bool {
    matches!(name, "mtw_howT" | "mtw_hob")
}

/// The drafter's share of the up-front device-memory plan, in bytes per tensor.
#[derive(Debug, Clone, Default)]
pub struct MtpPlan {
    pub weights: BTreeMap<String, u64>,
    pub state: BTreeMap<String, u64>,
    pub acts: BTreeMap<String, u64>,
}

impl MtpPlan {
    pub fn build(g: &MtpGeom) -> Self {
        let mut p = Self::default();
        let graphs = [
            build_ctx_graph(g, g.ctx_rows, &[]),
            build_block_graph(g, g.max_chunks, &[]),
            build_fold_graph(g, &[]),
        ];
        for gb in &graphs {
            for (name, _dt, _dims, bytes) in gb.persistent_tensor_specs() {
                let map = match role(&name) {
                    Role::Weight => &mut p.weights,
                    Role::State => &mut p.state,
                    Role::Act => &mut p.acts,
                    Role::External => continue,
                };
                let e = map.entry(name).or_insert(0);
                *e = (*e).max(bytes);
            }
        }
        p
    }

    fn sum(m: &BTreeMap<String, u64>) -> u64 {
        let mut l = HbmLedgerGuard::new();
        super::record_map(&mut l, HbmCat::CatOther, m);
        l.total_bytes()
    }

    /// Records every buffer in the verified ledger: weights (`CatWeights`), the context state
    /// (`CatKv`), activations (`CatScratch`).
    pub fn record(&self, l: &mut HbmLedgerGuard) {
        super::record_map(l, HbmCat::CatWeights, &self.weights);
        super::record_map(l, HbmCat::CatKv, &self.state);
        super::record_map(l, HbmCat::CatScratch, &self.acts);
    }

    /// The copy of the context rings prefix reuse keeps (`CatCheckpoints`).
    pub fn record_ring_copy(&self, g: &MtpGeom, l: &mut HbmLedgerGuard) {
        for (_, b) in self.rings(g) {
            l.record(HbmCat::CatCheckpoints, b);
        }
    }

    pub fn weights_bytes(&self) -> u64 {
        Self::sum(&self.weights)
    }

    pub fn state_bytes(&self) -> u64 {
        Self::sum(&self.state)
    }

    pub fn act_bytes(&self) -> u64 {
        Self::sum(&self.acts)
    }

    pub fn total(&self) -> u64 {
        let mut l = HbmLedgerGuard::new();
        self.record(&mut l);
        l.total_bytes()
    }

    /// The context rings of the windowed layers, `(name, bytes)`: the bounded part of the
    /// state (prefix reuse copies it; the other layers' caches keep every position).
    pub fn rings(&self, g: &MtpGeom) -> Vec<(String, u64)> {
        let mut out = Vec::new();
        for (l, _) in g.c.local.iter().enumerate().filter(|(_, &w)| w) {
            for kv in ["k", "v"] {
                let name = format!("mts_L{l}_{kv}");
                if let Some(&b) = self.state.get(&name) {
                    out.push((name, align256(b)));
                }
            }
        }
        out
    }
}

// ============================================================================
// Weights
// ============================================================================

/// Stored position `k` of a block of 128 channels holds channel `perm(k)`: the even channels,
/// then the odd ones (the family's split layout of f32 rows).
fn split_perm(k: usize) -> usize {
    if k < 64 {
        2 * k
    } else {
        2 * (k - 64) + 1
    }
}

fn bf16_to_f32(b: [u8; 2]) -> f32 {
    crate::fp8::bf16_to_f32(u16::from_le_bytes(b))
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Rows of a row-major BF16 matrix `rows x cols` reordered so that, inside every block of 128
/// rows, stored row `k` is row `split_perm(k)` (`cols` values each).
fn split_rows(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let rb = cols * 2;
    let mut out = vec![0u8; rows * rb];
    for r in 0..rows {
        let s = (r & !127) + split_perm(r & 127);
        out[r * rb..(r + 1) * rb].copy_from_slice(&src[s * rb..(s + 1) * rb]);
    }
    out
}

/// The two-level rotary tables (`ik_mtp.h`): `{128, 2, n}` f32, column `n` the angle `step n f`.
pub fn rope_table(theta: f64, step: u64, n: u64) -> Vec<f32> {
    let mut out = vec![0f32; (DH * 2 * n) as usize];
    for col in 0..n as usize {
        for lane in 0..DH as usize {
            let (half, j) = (lane / 64, lane % 64);
            let f = 2 * (j % 32) + half;
            let inv = theta.powf(-(2.0 * f as f64) / DH as f64);
            let ang = (col as f64) * (step as f64) * inv;
            out[col * 256 + lane] = ang.cos() as f32;
            out[col * 256 + 128 + lane] = ang.sin() as f32;
        }
    }
    out
}

/// Where the drafter packer reads its tensors: the checkpoint's `mtp.safetensors`, or a drafter
/// GGUF file presented under the checkpoint's names, shapes and element order ([`gguf::GgufMtp`]).
pub trait MtpSource {
    /// Checkpoint tensor `name` (its name in `mtp.safetensors`) as BF16 bytes of the checkpoint's
    /// row-major `shape`.
    fn bf16(&self, name: &str, shape: &[u64]) -> Result<Cow<'_, [u8]>, String>;

    /// The device image of drafter weight `name` when the source stores it ready (a file that
    /// keeps a pre-computed form of it); `None`: packed from the checkpoint's tensors.
    fn stored(&self, _name: &str, _g: &MtpGeom) -> Result<Option<Vec<u8>>, String> {
        Ok(None)
    }

    /// Whether the card folds the recurrent head through the unembedding at load (`false`: the
    /// source stores the fold, [`MtpSource::stored`] gives `mtw_fold` and `mtw_bf`).
    fn folds_on_card(&self) -> bool {
        true
    }
}

/// `mtp.safetensors` as a [`MtpSource`].
pub struct StMtp<'a>(pub &'a SafetensorsStore);

impl MtpSource for StMtp<'_> {
    fn bf16(&self, name: &str, shape: &[u64]) -> Result<Cow<'_, [u8]>, String> {
        let t = self
            .0
            .get(name)
            .map_err(|e| format!("drafter tensor '{name}': {e}"))?;
        if t.dtype != "BF16" || t.shape != shape {
            return Err(format!(
                "drafter tensor '{name}' is {} {:?}, expected BF16 {shape:?}",
                t.dtype, t.shape
            ));
        }
        self.0
            .tensor_bytes(name)
            .map_err(|e| format!("read '{name}': {e}"))?
            .map(Cow::Borrowed)
            .ok_or_else(|| format!("drafter tensor '{name}' is not mapped"))
    }
}

/// File name of the Inkling 2 drafter's activation-scale table inside its FP8 directory.
pub const MTP_ACT_TABLE_FILE: &str = "act_scales_ik_mtp.txt";

/// Converts CLI/config `--draft-head` to the verified Bend enum [`IkMtpHeadPrec`].
pub fn mtp_head_prec_req(head: Option<bool>) -> IkMtpHeadPrec {
    match head {
        None => IkMtpHeadPrec::IkMtpHeadAuto,
        Some(false) => IkMtpHeadPrec::IkMtpHeadBf16,
        Some(true) => IkMtpHeadPrec::IkMtpHeadFp8,
    }
}

/// Path of the Inkling 2 drafter's activation-scale table: `--draft-fp8-act`, else
/// `GAUDIUM_DRAFT_FP8_ACT`, else `<model_dir>-gaudium-pc/act_scales_ik_mtp.txt`.
pub fn mtp_act_table_path(
    model_dir: &std::path::Path,
    opts: &crate::engine::step_opts::StepOpts,
) -> std::path::PathBuf {
    opts.draft_fp8_act
        .clone()
        .or_else(|| {
            std::env::var_os("GAUDIUM_DRAFT_FP8_ACT")
                .filter(|v| !v.is_empty())
                .map(std::path::PathBuf::from)
        })
        .unwrap_or_else(|| {
            crate::engine::fp8_pack::default_fp8_dir(model_dir).join(MTP_ACT_TABLE_FILE)
        })
}

/// Every activation site name required in the drafter's calibration table for `g`.
pub fn required_mtp_sites(g: &MtpGeom) -> Vec<String> {
    let mut sites = Vec::new();
    for c in 0..g.c.local.len().min(3) {
        sites.push(format!("mt_c{c}"));
    }
    for l in 0..g.c.local.len() {
        for s in ["a", "core", "b", "act"] {
            sites.push(format!("mt_L{l}_{s}"));
        }
    }
    if g.fp8_head {
        sites.push("mt_z".to_owned());
    }
    sites
}

/// Validates that `act` contains every drafter site required by `g`.
pub fn check_mtp_act_table(
    g: &MtpGeom,
    act: &BTreeMap<String, ActScale>,
    path: &std::path::Path,
) -> Result<(), String> {
    let missing: Vec<String> = required_mtp_sites(g)
        .into_iter()
        .filter(|s| !act.contains_key(s))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "Inkling 2 drafter FP8 table {} is missing {} site(s) (first: '{}'); calibrate with `--draft-fp8-calibrate {}`",
            path.display(),
            missing.len(),
            missing[0],
            path.display()
        ));
    }
    Ok(())
}

/// Returns whether a drafter source folds its latent head through the trunk unembedding on-card.
pub(super) fn weights_fold_on_card(w: &MtpWeights) -> Result<bool, String> {
    match w {
        MtpWeights::Checkpoint => Ok(true),
        MtpWeights::Gguf(path) => Ok(gguf::GgufMtp::open(path)?.folds_on_card()),
    }
}

/// Read-only access to the trunk's packed `W_head` BF16 image (`[vocab_pad, hid]`) when
/// `--draft-head fp8` quantizes a drafter-private FP8 head copy.
pub(super) trait TrunkHead {
    fn head_bf16(&self) -> Result<Vec<u8>, String>;
}

impl TrunkHead for super::packer::IkPacker<'_> {
    fn head_bf16(&self) -> Result<Vec<u8>, String> {
        self.pack("W_head").map(Cow::into_owned)
    }
}

/// Packs the drafter's weights from a [`MtpSource`].
pub(super) struct MtpPacker<'a> {
    src: &'a dyn MtpSource,
    g: &'a MtpGeom,
    act: BTreeMap<String, ActScale>,
    cache_dir: Option<std::path::PathBuf>,
    trunk: Option<&'a dyn TrunkHead>,
    threads: usize,
    memo: std::cell::RefCell<Option<(String, Vec<f32>)>>,
}

impl<'a> MtpPacker<'a> {
    pub fn new(src: &'a dyn MtpSource, g: &'a MtpGeom) -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16);
        Self {
            src,
            g,
            act: BTreeMap::new(),
            cache_dir: None,
            trunk: None,
            threads,
            memo: std::cell::RefCell::new(None),
        }
    }

    pub fn with_fp8(
        mut self,
        act: BTreeMap<String, ActScale>,
        cache_dir: Option<std::path::PathBuf>,
        trunk: Option<&'a dyn TrunkHead>,
    ) -> Self {
        self.act = act;
        self.cache_dir = cache_dir;
        self.trunk = trunk;
        self
    }

    fn layer_shape(&self, what: &str) -> Option<(usize, usize)> {
        let w = match what {
            "Wkvc" | "Wkv" => MtpW::MtpWkv,
            "Wq" => MtpW::MtpWq,
            "Wo" => MtpW::MtpWo,
            "Wgu" => MtpW::MtpWgu,
            "Wd" => MtpW::MtpWd,
            _ => return None,
        };
        let (n, k) = self.g.w_shape(w);
        Some((n as usize, k as usize))
    }

    fn quantise_matrix(
        &self,
        ckey: &str,
        n: usize,
        k: usize,
        load_bf16: impl FnOnce() -> Result<Vec<u8>, String>,
    ) -> Result<(Vec<u8>, Vec<f32>), String> {
        if let Some(dir) = &self.cache_dir {
            if let Some(hit) = cache_load_fp8(dir, ckey, n, k)
                .map_err(|e| format!("read drafter FP8 cache {}: {e}", dir.display()))?
            {
                return Ok(hit);
            }
        }
        let bf = load_bf16()?;
        if bf.len() != n * k * 2 {
            return Err(format!(
                "drafter weight '{ckey}' has {} bytes, expected BF16 {n} x {k}",
                bf.len()
            ));
        }
        let vals: Vec<u16> = bf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        drop(bf);
        let (w8, scale, _) = quantize_rows_bf16(&vals, n, k, self.threads)
            .map_err(|e| format!("drafter weight '{ckey}': {e}"))?;
        if let Some(dir) = &self.cache_dir {
            cache_store_fp8(dir, ckey, &w8, &scale)
                .map_err(|e| format!("write drafter FP8 cache {}: {e}", dir.display()))?;
        }
        Ok((w8, scale))
    }

    fn take_or_quantise_scale(
        &self,
        wname: &str,
        n: usize,
        k: usize,
        load_bf16: impl FnOnce() -> Result<Vec<u8>, String>,
    ) -> Result<Vec<u8>, String> {
        let memo = self.memo.borrow_mut().take();
        let scale = match memo {
            Some((m, s)) if m == wname => s,
            _ => self.quantise_matrix(wname, n, k, load_bf16)?.1,
        };
        Ok(f32_bytes(&scale))
    }

    fn raw(&self, name: &str, shape: &[u64]) -> Result<Cow<'a, [u8]>, String> {
        self.src.bf16(name, shape)
    }

    fn f32s(&self, name: &str, shape: &[u64]) -> Result<Vec<f32>, String> {
        Ok(self
            .raw(name, shape)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(*b))
            .collect())
    }

    /// `softmax(fuse_weight)` per row, in f64.
    pub fn alpha(&self) -> Result<Vec<f32>, String> {
        let w = self.f32s("fuse_weight", &[4, 4])?;
        let mut out = Vec::with_capacity(16);
        for r in 0..4 {
            let row: Vec<f64> = w[4 * r..4 * r + 4].iter().map(|&x| x as f64).collect();
            let m = row.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = row.iter().map(|x| (x - m).exp()).collect();
            let s: f64 = e.iter().sum();
            out.extend(e.iter().map(|x| (x / s) as f32));
        }
        Ok(out)
    }

    /// The device image of weight `name` (`None`: computed on the card at load, or an input of
    /// that computation the source makes unnecessary).
    pub fn pack(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        if (self.g.fp8_layers || self.g.fp8_head)
            && name.starts_with("mt_")
            && (name.ends_with("_cs") || name.ends_with("_sa"))
        {
            let (site, is_cs) = site_of_cast_scale(name)
                .ok_or_else(|| format!("unexpected drafter cast scale tensor '{name}'"))?;
            let a = self.act.get(site).ok_or_else(|| {
                format!("Inkling 2 drafter FP8 table has no site '{site}' (tensor '{name}')")
            })?;
            let v = if is_cs { a.cs() } else { a.sa() };
            return Ok(Some(v.to_le_bytes().to_vec()));
        }
        if self.g.fp8_head && (name == "mtw_W_head" || name == "mtw_W_head_scale") {
            let (n, k) = (self.g.vocab_pad as usize, self.g.c.hid as usize);
            let load = || {
                self.trunk
                    .ok_or_else(|| "Inkling 2 drafter FP8 head requires trunk unembedding".to_string())?
                    .head_bf16()
            };
            if name == "mtw_W_head_scale" {
                return Ok(Some(self.take_or_quantise_scale("mtw_W_head", n, k, load)?));
            }
            let (w8, scale) = self.quantise_matrix("mtw_W_head", n, k, load)?;
            *self.memo.borrow_mut() = Some(("mtw_W_head".to_owned(), scale));
            return Ok(Some(w8));
        }
        if self.g.fp8_layers {
            if let Some((l, what)) = name
                .strip_prefix("mtw_L")
                .and_then(|r| r.split_once('_'))
                .and_then(|(l, w)| l.parse::<usize>().ok().map(|l| (l, w)))
                .filter(|&(l, _)| l < self.g.c.local.len())
            {
                let _ = l;
                if let Some(base) = what.strip_suffix("_scale") {
                    if let Some((n, k)) = self.layer_shape(base) {
                        let wname = &name[..name.len() - "_scale".len()];
                        let s = self.take_or_quantise_scale(wname, n, k, || {
                            self.pack_bf16(wname)?.ok_or_else(|| {
                                format!("missing BF16 image for drafter weight '{wname}'")
                            })
                        })?;
                        return Ok(Some(s));
                    }
                }
                if let Some((n, k)) = self.layer_shape(what) {
                    let (w8, scale) = self.quantise_matrix(name, n, k, || {
                        self.pack_bf16(name)?.ok_or_else(|| {
                            format!("missing BF16 image for drafter weight '{name}'")
                        })
                    })?;
                    *self.memo.borrow_mut() = Some((name.to_owned(), scale));
                    return Ok(Some(w8));
                }
            }
        }
        self.pack_bf16(name)
    }

    fn pack_bf16(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        if let Some(v) = self.src.stored(name, self.g)? {
            return Ok(Some(v));
        }
        // computed on the card at load, or (the source stores the fold) never read
        if computed(name) || (fold_input(name) && !self.src.folds_on_card()) {
            return Ok(None);
        }
        let c = &self.g.c;
        let (h, rk) = (c.hid, c.rank);
        let kvh = DH * c.nkv;
        let v = |x: Cow<'_, [u8]>| Ok(Some(x.into_owned()));
        match name {
            "mtw_alpha" => return Ok(Some(f32_bytes(&self.alpha()?))),
            "mtw_wmix" => {
                let mut out = Vec::new();
                for l in 0..3 {
                    out.extend_from_slice(
                        &self.raw(&format!("layers.{l}.dflare_norm.weight"), &[h])?,
                    );
                }
                out.extend_from_slice(&self.raw("markov_head.dflare_norm.weight", &[h])?);
                return Ok(Some(out));
            }
            "mtw_rope_hi" => {
                return Ok(Some(f32_bytes(&rope_table(
                    c.theta,
                    ROPE_LO,
                    self.g.rope_hi,
                ))))
            }
            "mtw_rope_lo" => return Ok(Some(f32_bytes(&rope_table(c.theta, 1, ROPE_LO)))),
            "mtw_mask" => {
                return Ok(Some(
                    self.raw("mask_embed", &[h])?.repeat((c.block - 1) as usize),
                ))
            }
            "mtw_norm" => return v(self.raw("norm.weight", &[h])?),
            "mtw_zero" => return Ok(Some(vec![0u8; (rk * 2) as usize])),
            "mtw_w1" => return v(self.raw("markov_head.markov_w1.weight", &[self.g.vocab_in, rk])?),
            "mtw_hob" => return v(self.raw("markov_head.hidden_out.bias", &[h])?),
            "mtw_howT" => {
                let w = self.raw("markov_head.hidden_out.weight", &[h, rk])?;
                let mut out = vec![0u8; w.len()];
                for i in 0..h as usize {
                    for j in 0..rk as usize {
                        let (s, d) = ((i * rk as usize + j) * 2, (j * h as usize + i) * 2);
                        out[d..d + 2].copy_from_slice(&w[s..s + 2]);
                    }
                }
                return Ok(Some(out));
            }
            "mtw_Wzf" | "mtw_Wsw" => {
                let cols = 2 * rk + 2 * h;
                let w = self.raw("markov_head.rnn_proj.weight", &[3 * rk, cols])?;
                let rows = split_rows(&w, (3 * rk) as usize, cols as usize);
                let (lo, hi) = if name == "mtw_Wsw" {
                    (0, 2 * rk)
                } else {
                    (2 * rk, cols)
                };
                let mut out = Vec::with_capacity(((hi - lo) * 3 * rk * 2) as usize);
                for r in 0..(3 * rk) as usize {
                    let base = r * cols as usize * 2;
                    out.extend_from_slice(&rows[base + lo as usize * 2..base + hi as usize * 2]);
                }
                return Ok(Some(out));
            }
            "mtw_rnnb" => {
                let b = self.f32s("markov_head.rnn_proj.bias", &[3 * rk])?;
                let p: Vec<f32> = (0..b.len())
                    .map(|r| b[(r & !127) + split_perm(r & 127)])
                    .collect();
                return Ok(Some(f32_bytes(&p)));
            }
            _ => {}
        }
        let Some((l, what)) = name
            .strip_prefix("mtw_L")
            .and_then(|r| r.split_once('_'))
            .and_then(|(l, w)| l.parse::<usize>().ok().map(|l| (l, w)))
            .filter(|&(l, _)| l < c.local.len())
        else {
            return Err(format!("Inkling 2 drafter: no packing rule for '{name}'"));
        };
        let p = format!("layers.{l}.");
        let a = format!("{p}self_attn.");
        // keys as stored, values with their channels in the split order of each head
        let kv = |k: &str, vn: &str| -> Result<Option<Vec<u8>>, String> {
            let mut out = self.raw(&format!("{a}{k}"), &[kvh, h])?.into_owned();
            out.extend(split_rows(
                &self.raw(&format!("{a}{vn}"), &[kvh, h])?,
                kvh as usize,
                h as usize,
            ));
            Ok(Some(out))
        };
        match what {
            "Wkvc" => kv("k_proj_ctx.weight", "v_proj_ctx.weight"),
            "Wkv" => kv("k_proj.weight", "v_proj.weight"),
            "knc" => v(self.raw(&format!("{a}k_norm_ctx.weight"), &[DH])?),
            "qn" => v(self.raw(&format!("{a}q_norm.weight"), &[DH])?),
            "kn" => v(self.raw(&format!("{a}k_norm.weight"), &[DH])?),
            "Wq" => v(self.raw(&format!("{a}q_proj.weight"), &[DH * c.nh, h])?),
            "Wo" => v(self.raw(&format!("{a}o_proj.weight"), &[h, DH * c.nh])?),
            "win" => v(self.raw(&format!("{p}input_layernorm.weight"), &[h])?),
            "wpost" => v(self.raw(&format!("{p}post_attention_layernorm.weight"), &[h])?),
            "Wgu" => {
                let mut out = self
                    .raw(&format!("{p}mlp.gate_proj.weight"), &[c.ff, h])?
                    .into_owned();
                out.extend_from_slice(&self.raw(&format!("{p}mlp.up_proj.weight"), &[c.ff, h])?);
                Ok(Some(out))
            }
            "Wd" => v(self.raw(&format!("{p}mlp.down_proj.weight"), &[h, c.ff])?),
            _ => Err(format!("Inkling 2 drafter: no packing rule for '{name}'")),
        }
    }
}

// ============================================================================
// Runtime
// ============================================================================

/// Acceptance and timing of the drafter over one request.
#[derive(Debug, Default, Clone)]
pub struct MtpStats {
    pub blocks: u64,
    /// `accepted_at[j]`: blocks whose draft `j` was accepted (with every draft before it).
    pub accepted_at: Vec<u64>,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub ctx_ms: f64,
}

/// The drafter's device state: addresses, recipes, the Markov context's row.
pub(super) struct MtpState {
    pub g: MtpGeom,
    pub taps: [MtpTap; 4],
    pub(super) elf_hashes: Vec<(String, String)>,
    pub(super) samp_elf_hashes: Vec<(String, String)>,
    pub plan: MtpPlan,
    pub(super) addr: BTreeMap<String, u64>,
    pub(super) lane: usize,
    ctx_recipes: HashMap<u64, CompiledRecipe>,
    /// Prepared context launches: `(lane, rows, decode)` (a decode launch reads the verify's taps,
    /// a prefill launch the tile's row buffers).
    /// By `(lane, rows, decode, slot)`: a decode pass reads the step taps' slot buffer the
    /// verify step wrote (`slot` 0 without taps, and for a prefill tile).
    ctx_prepared: HashMap<(usize, u64, bool, u64), PreparedLaunch>,
    blk: BTreeMap<u64, (CompiledRecipe, PreparedLaunch)>,
    blk_samp: BTreeMap<u64, (CompiledRecipe, PreparedLaunch)>,
    /// Column of `mt_c3` that holds the Markov context of the next block (the last committed
    /// position before its anchor).
    pub fidx: u64,
    pub stats: MtpStats,
    pub dump_dir: Option<std::path::PathBuf>,
    /// FP8 activation-scale calibration (`--draft-fp8-calibrate`), BF16 drafter only.
    pub calib: Option<(std::path::PathBuf, ActCalibrator)>,
}

impl MtpState {
    pub fn new(
        g: MtpGeom,
        taps: [MtpTap; 4],
        elf_hashes: Vec<(String, String)>,
        samp_elf_hashes: Vec<(String, String)>,
        plan: MtpPlan,
    ) -> Self {
        Self {
            g,
            taps,
            elf_hashes,
            samp_elf_hashes,
            plan,
            addr: BTreeMap::new(),
            lane: 0,
            ctx_recipes: HashMap::new(),
            ctx_prepared: HashMap::new(),
            blk: BTreeMap::new(),
            blk_samp: BTreeMap::new(),
            fidx: 0,
            stats: MtpStats::default(),
            dump_dir: super::mtp_dump_dir_from_env(),
            calib: None,
        }
    }

    /// Preserves drafter recipe handles without calling `synRecipeDestroy` when device teardown
    /// cannot prove streams have drained cleanly.
    pub(super) fn leak_recipes_for_device_teardown(&mut self) {
        for r in self.ctx_recipes.values_mut() {
            r.leak_for_device_teardown();
        }
        for (r, _) in self.blk.values_mut() {
            r.leak_for_device_teardown();
        }
        for (r, _) in self.blk_samp.values_mut() {
            r.leak_for_device_teardown();
        }
    }

    /// Records the address of a planned tensor.
    pub fn set_addr(&mut self, name: &str, addr: u64) {
        self.addr.insert(name.to_string(), addr);
    }

    pub fn addr(&self, name: &str) -> u64 {
        self.addr[name]
    }

    /// `(address, bytes)` of every context state tensor.
    pub fn state_extents(&self) -> Vec<(u64, u64)> {
        self.plan
            .state
            .iter()
            .map(|(n, &b)| (self.addr[n], b))
            .collect()
    }
}

impl Inkling2Engine {
    pub(super) fn mtp_ref(&self) -> &MtpState {
        self.mtp.as_ref().expect("drafter configured")
    }

    pub(super) fn mtp_mut(&mut self) -> &mut MtpState {
        self.mtp.as_mut().expect("drafter configured")
    }

    /// The binding pool of a drafter recipe: the main model's shared tensors and every planned
    /// drafter tensor.
    fn mtp_pool(&self) -> BTreeMap<String, u64> {
        let mut pool = self.mtp_ref().addr.clone();
        for n in MAIN_SHARED {
            pool.insert((*n).to_string(), self.weights_addr[*n]);
        }
        if self.samp_ready {
            for name in [
                crate::engine::sampler::SAMP_F,
                crate::engine::sampler::SAMP_I,
                crate::engine::sampler::SAMP_RSEL,
            ] {
                if let Some(&(addr, _)) = self.step_act_addr.get(name) {
                    pool.insert(name.to_string(), addr);
                }
            }
        }
        pool
    }

    /// Uploads the drafter's weights, zeroes its context state and folds the head's latent map
    /// through the unembedding on the card. When `pre_fold` is `Some`, uses that precompiled
    /// (and shared-workspace-bound) fold recipe instead of compiling after sealing.
    pub(super) fn mtp_init(
        &mut self,
        model_dir: &std::path::Path,
        stage: &mut PinnedBuf,
        act: BTreeMap<String, ActScale>,
        fp8_cache: Option<&std::path::Path>,
        trunk: Option<&dyn TrunkHead>,
        pre_fold: Option<&CompiledRecipe>,
    ) -> Result<(), String> {
        let store;
        let st_src;
        let gg_src;
        let src: &dyn MtpSource = match &self.mtp_ref().g.c.weights {
            MtpWeights::Checkpoint => {
                let path = model_dir.join(MTP_FILE);
                store = SafetensorsStore::open_file(&path)
                    .map_err(|e| format!("open {}: {e}", path.display()))?;
                st_src = StMtp(&store);
                &st_src
            }
            MtpWeights::Gguf(path) => {
                gg_src = gguf::GgufMtp::open(path)?;
                &gg_src
            }
        };
        let folds = src.folds_on_card();
        if self.verbose {
            let file = match &self.mtp_ref().g.c.weights {
                MtpWeights::Checkpoint => model_dir.join(MTP_FILE),
                MtpWeights::Gguf(p) => p.clone(),
            };
            let st = self.mtp_ref();
            let prec = match (st.g.fp8_layers, st.g.fp8_head) {
                (true, true) => "FP8 layers + FP8 head",
                (true, false) => "FP8 layers + BF16 head",
                (false, _) => "BF16",
            };
            eprintln!(
                "[gaudium] inkling2 drafter weights from {} ({prec}, {})",
                file.display(),
                if folds {
                    "head folded through the unembedding on the card"
                } else {
                    "folded head as stored in the file"
                }
            );
        }
        let st = self.mtp_ref();
        let packer = MtpPacker::new(src, &st.g).with_fp8(
            act,
            fp8_cache.map(std::path::Path::to_path_buf),
            trunk,
        );
        let mut uploads = Vec::new();
        for (name, &bytes) in &st.plan.weights {
            if let Some(data) = packer.pack(name)? {
                if data.len() as u64 != bytes {
                    return Err(format!(
                        "drafter weight '{name}' packed size {} != graph tensor size {bytes}",
                        data.len()
                    ));
                }
                uploads.push((st.addr[name], data));
            }
        }
        for (addr, data) in uploads {
            self.dev
                .upload_h2d_chunked(&data, addr, stage)
                .map_err(|e| format!("upload drafter weight: {e}"))?;
        }
        stage.as_mut_slice().fill(0);
        for (addr, bytes) in self.mtp_ref().state_extents() {
            self.dev
                .zero_hbm_chunked(addr, bytes, stage)
                .map_err(|e| format!("zero drafter state: {e}"))?;
        }
        if !folds {
            // the drafter file stores the fold (uploaded above)
            return Ok(());
        }
        let compiled_fold;
        let r = match pre_fold {
            Some(pre) => pre,
            None => {
                let gb = build_fold_graph(&self.mtp_ref().g, &self.mtp_ref().elf_hashes);
                compiled_fold = self.compile(&gb, "drafter fold")?;
                &compiled_fold
            }
        };
        let bind = select_exact_bindings(r, &self.mtp_pool())?;
        r.launch_checked(&self.dev, &bind)
            .map_err(|e| format!("launch drafter fold: {e}"))?;
        self.sync_compute("drafter fold")?;
        Ok(())
    }

    pub(super) fn mtp_has_ctx(&self, rows: u64) -> bool {
        self.mtp_ref().ctx_recipes.contains_key(&rows)
    }

    pub(super) fn mtp_ctx_graph(&self, rows: u64) -> GraphBuilder {
        let st = self.mtp_ref();
        build_ctx_graph(&st.g, rows, &st.elf_hashes)
    }

    pub(super) fn mtp_ensure_ctx(&mut self, t: u64, decode: bool) -> Result<(), String> {
        if !self.mtp_ref().ctx_recipes.contains_key(&t) {
            let gb = self.mtp_ctx_graph(t);
            let r = self.compile(&gb, &format!("drafter context T={t}"))?;
            self.mtp_mut().ctx_recipes.insert(t, r);
        }
        let lane = self.mtp_ref().lane;
        let slot = if decode { self.step_slot_written() } else { 0 };
        if self.mtp_ref().ctx_prepared.contains_key(&(lane, t, decode, slot)) {
            return Ok(());
        }
        let mut pool = self.mtp_pool();
        let taps = self.mtp_ref().taps;
        for (j, tap) in taps.iter().enumerate() {
            let addr = if decode {
                self.step_tensor_written(&tap.step_name())
            } else {
                match *tap {
                    MtpTap::Source(s) => self.src_buf(s),
                    MtpTap::Final => self.pf_hfin,
                }
            };
            pool.insert(format!("mti_tap{j}"), addr);
        }
        pool.insert(
            "mti_ccur".into(),
            if decode {
                self.step_act_addr["cursor"].0
            } else {
                self.pf_cursor
            },
        );
        let r = &self.mtp_ref().ctx_recipes[&t];
        let exact = select_exact_bindings(r, &pool)?;
        let prepared = r
            .prepare_launch(&exact)
            .map_err(|e| format!("prepare drafter context T={t}: {e}"))?;
        self.mtp_mut().ctx_prepared.insert((lane, t, decode, slot), prepared);
        Ok(())
    }

    /// Queues the drafter's context of `t` rows whose taps the last pass left behind (`decode`:
    /// a verify pass; otherwise a prefill tile, whose final norm output is in `pf_hfin`). The
    /// rows' positions are in the pass's cursor. Nothing is synced.
    pub(super) fn mtp_ctx(&mut self, t: u64, decode: bool) -> Result<f64, String> {
        let tc = Instant::now();
        self.mtp_ensure_ctx(t, decode)?;
        let compile_ms = tc.elapsed().as_secs_f64() * 1000.0;
        let slot = if decode { self.step_slot_written() } else { 0 };
        let st = self.mtp_ref();
        st.ctx_recipes[&t]
            .launch_prepared(&self.dev, &st.ctx_prepared[&(st.lane, t, decode, slot)])
            .map_err(|e| format!("launch drafter context T={t}: {e}"))?;
        Ok(compile_ms)
    }

    /// Sets the column of the last context pass that holds the Markov context of the next block:
    /// the row of the last committed position before the next anchor (`row` of a pass of `rows`).
    pub(super) fn mtp_set_frnn(&mut self, row: u64, rows: u64) {
        self.mtp_mut().fidx = mtp_frnn_row(row, rows);
    }

    pub(super) fn mtp_block_jobs(&self, nch: u64) -> Vec<crate::engine::DecodeRecipe> {
        let Some(st) = &self.mtp else { return Vec::new() };
        let mut jobs = Vec::new();
        if !st.blk.contains_key(&nch) {
            jobs.push(crate::engine::DecodeRecipe::InklingDraft(nch, false));
        }
        if self.samp_ready && !st.samp_elf_hashes.is_empty() && !st.blk_samp.contains_key(&nch) {
            jobs.push(crate::engine::DecodeRecipe::InklingDraft(nch, true));
        }
        jobs
    }

    pub(super) fn mtp_block_graph(&self, nch: u64, sampled: bool) -> GraphBuilder {
        let st = self.mtp_ref();
        if sampled {
            build_block_graph_samp(&st.g, nch, &st.samp_elf_hashes)
        } else {
            build_block_graph(&st.g, nch, &st.elf_hashes)
        }
    }

    fn mtp_ensure_block(&mut self, nch: u64, sampled: bool) -> Result<(), String> {
        let st = self.mtp_ref();
        let use_samp = sampled && self.samp_ready && !st.samp_elf_hashes.is_empty();
        if use_samp {
            if st.blk_samp.contains_key(&nch) {
                return Ok(());
            }
            let gb = self.mtp_block_graph(nch, true);
            let r = self.compile(&gb, &format!("drafter sampled block ({nch} chunks)"))?;
            let exact = select_exact_bindings(&r, &self.mtp_pool())?;
            let prepared = r
                .prepare_launch(&exact)
                .map_err(|e| format!("prepare drafter sampled block: {e}"))?;
            self.mtp_mut().blk_samp.insert(nch, (r, prepared));
            return Ok(());
        }
        if st.blk.contains_key(&nch) {
            return Ok(());
        }
        let gb = self.mtp_block_graph(nch, false);
        let r = self.compile(&gb, &format!("drafter block ({nch} chunks)"))?;
        let exact = select_exact_bindings(&r, &self.mtp_pool())?;
        let prepared = r
            .prepare_launch(&exact)
            .map_err(|e| format!("prepare drafter block: {e}"))?;
        self.mtp_mut().blk.insert(nch, (r, prepared));
        Ok(())
    }

    /// The chunks of the global layer's cache a block at anchor position `p` reads.
    pub(super) fn mtp_bucket(&self, p: u64) -> u64 {
        step_bucket(mtp_ctx_chunks(p, IK_CHUNK), self.max_chunks)
    }

    /// Compiles the block recipe a block at anchor position `p` needs (first use is not decode
    /// time). Returns the milliseconds spent.
    pub(super) fn mtp_prepare_block(&mut self, p: u64, sampled: bool) -> Result<f64, String> {
        let t0 = Instant::now();
        let nch = self.mtp_bucket(p);
        self.mtp_ensure_block(nch, sampled)?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Drafts the block anchored on `anchor` at position `p` (the context must hold every
    /// position before `p`): returns the `block - 1` drafted tokens.
    pub(super) fn mtp_draft(
        &mut self,
        anchor: i32,
        p: u64,
        sampled: bool,
    ) -> Result<Vec<i32>, String> {
        let nch = self.mtp_bucket(p);
        self.mtp_ensure_block(nch, sampled)?;
        let (b, window, fidx, use_samp) = {
            let st = self.mtp_ref();
            (
                st.g.c.block as usize,
                st.g.c.window,
                st.fidx,
                sampled && self.samp_ready && !st.samp_elf_hashes.is_empty(),
            )
        };
        let seen_w = mtp_ctx_seen(p, window, true);
        let seen_g = mtp_ctx_seen(p, window, false);
        let (a_anchor, a_fidx, a_ctl, a_out) = {
            let st = self.mtp_ref();
            (
                st.addr("mt_anchor"),
                st.addr("mt_fidx"),
                st.addr("mt_ctl"),
                st.addr("mt_drafts"),
            )
        };
        let buf = self.stage_io.as_mut_slice();
        buf[..4].copy_from_slice(&anchor.to_le_bytes());
        for k in 0..b {
            buf[64 + 4 * k..68 + 4 * k].copy_from_slice(&(fidx as i32).to_le_bytes());
        }
        // ctl: [p, context positions the global layer sees, a windowed layer sees]
        let ctl = [p as i32, seen_g as i32, seen_w as i32, 0, 0, 0, 0, 0];
        for (k, v) in ctl.iter().enumerate() {
            buf[512 + 4 * k..516 + 4 * k].copy_from_slice(&v.to_le_bytes());
        }
        self.dev
            .copy_h2d_pinned_batch_sync(
                &self.stage_io,
                &[(0, 4, a_anchor), (64, 4 * b, a_fidx), (512, 32, a_ctl)],
            )
            .map_err(|e| format!("write drafter inputs H2D: {e}"))?;
        {
            let st = self.mtp_ref();
            let (r, prepared) = if use_samp {
                &st.blk_samp[&nch]
            } else {
                &st.blk[&nch]
            };
            r.launch_prepared(&self.dev, prepared)
                .map_err(|e| format!("launch drafter block (p={p}): {e}"))?;
        }
        // readout: the first launch call of the decode step's group returned
        self.live.launch_submitted();
        self.sync_compute("drafter block")?;
        if self.mtp_ref().calib.is_some() {
            self.mtp_calibrate_block()?;
        }
        let n = b - 1;
        self.dev
            .copy_d2h_pinned_sync(a_out, &mut self.stage_io, n * 4)
            .map_err(|e| format!("read drafts D2H: {e}"))?;
        let drafts: Vec<i32> = self.stage_io.as_slice()[..n * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        if let Some(dir) = self.mtp_mut().dump_dir.take() {
            self.mtp_dump(&dir)?;
        }
        Ok(drafts)
    }

    /// Reads the drafter's context-projection input mixes (`mt_c0..2`, `valid_rows` valid columns)
    /// into the drafter calibration table. The caller has synchronised the compute stream.
    pub(super) fn mtp_calibrate_ctx(&mut self, valid_rows: u64) -> Result<(), String> {
        if valid_rows == 0 {
            return Ok(());
        }
        let hid = self.mtp_ref().g.c.hid;
        let nc = self.mtp_ref().g.c.local.len().min(3);
        let addrs: Vec<(String, u64)> = (0..nc)
            .map(|c| {
                let s = format!("mt_c{c}");
                let a = self.mtp_ref().addr(&s);
                (s, a)
            })
            .collect();
        let st = self.mtp.as_mut().expect("drafter configured");
        if let Some((_, cal)) = st.calib.as_mut() {
            for (site, addr) in addrs {
                cal.observe(&self.dev, &site, addr, hid, valid_rows)?;
            }
        }
        Ok(())
    }

    /// Reads all block-drafter GEMM input sites (`mt_L{l}_{a,core,b,act}` and `mt_z`) into the
    /// drafter calibration table. The caller has synchronised the compute stream.
    fn mtp_calibrate_block(&mut self) -> Result<(), String> {
        let (nl, hid, nh, ff, b) = {
            let c = &self.mtp_ref().g.c;
            (c.local.len(), c.hid, c.nh, c.ff, c.block)
        };
        let mut obs = Vec::with_capacity(nl * 4 + 1);
        for l in 0..nl {
            for (suffix, feat) in [
                ("a", hid),
                ("core", DH * nh),
                ("b", hid),
                ("act", ff),
            ] {
                let s = format!("mt_L{l}_{suffix}");
                let a = self.mtp_ref().addr(&s);
                obs.push((s, a, feat));
            }
        }
        obs.push(("mt_z".to_owned(), self.mtp_ref().addr("mt_z"), hid));
        let st = self.mtp.as_mut().expect("drafter configured");
        if let Some((_, cal)) = st.calib.as_mut() {
            for (site, addr, feat) in obs {
                cal.observe(&self.dev, &site, addr, feat, b)?;
            }
            cal.add_rows(b);
        }
        Ok(())
    }

    /// Writes the drafter calibration table gathered so far to the configured path.
    pub(super) fn mtp_calibrate_store(&self) -> Result<(), String> {
        let Some((path, cal)) = self.mtp_ref().calib.as_ref() else {
            return Ok(());
        };
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = std::fs::create_dir_all(parent);
        }
        crate::fp8::store_act_scales(path, &cal.table(), &cal.kept(), crate::fp8::LIVE_REQUESTS)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        if self.verbose {
            eprintln!(
                "[gaudium] inkling2 drafter FP8 calibration: {} sites over {} block rows -> {}",
                cal.table().len(),
                cal.rows_seen(),
                path.display()
            );
        }
        Ok(())
    }

    /// Debug (`GAUDIUM_IK_MTP_DUMP`): writes every drafter activation of the last block, the
    /// first rows of every context state and the last prefill tile's taps to `dir`.
    fn mtp_dump(&mut self, dir: &std::path::Path) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let cap = self.stage_io.as_slice().len();
        let st = self.mtp_ref();
        let mut list: Vec<(String, u64, u64)> = st
            .plan
            .acts
            .iter()
            .chain(st.plan.state.iter())
            .map(|(n, &b)| (n.clone(), st.addr[n], b.min(64 << 20)))
            .collect();
        // the main model's taps of the last prefill tile, as the context recipe read them
        let tile_bytes = self.dims.hid * self.prefill_tile * 2;
        for (j, tap) in st.taps.iter().enumerate() {
            let addr = match *tap {
                MtpTap::Source(s) => self.src_buf(s),
                MtpTap::Final => self.pf_hfin,
            };
            list.push((format!("mti_tap{j}"), addr, tile_bytes));
        }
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

    /// Records one block's outcome.
    pub(super) fn mtp_record(&mut self, n_drafts: usize, accepted: usize) {
        let s = &mut self.mtp_mut().stats;
        if s.accepted_at.len() < n_drafts {
            s.accepted_at.resize(n_drafts, 0);
        }
        s.blocks += 1;
        for a in s.accepted_at.iter_mut().take(accepted) {
            *a += 1;
        }
    }

    /// Starts a request's statistics.
    pub(super) fn mtp_begin_request(&mut self) {
        self.mtp_mut().stats = MtpStats::default();
    }

    /// The request's acceptance and timing, one line.
    pub(super) fn mtp_summary(&self) -> String {
        let s = &self.mtp_ref().stats;
        let n = s.blocks.max(1) as f64;
        let per: Vec<String> = s
            .accepted_at
            .iter()
            .map(|&a| format!("{:.3}", a as f64 / n))
            .collect();
        let mean: f64 = s.accepted_at.iter().map(|&a| a as f64).sum::<f64>() / n;
        format!(
            "blocks={} accepted/block={mean:.3} accept-rate per draft position=[{}] ms/draft-launch={:.3} ms/verify-launch={:.3} ms/context-launch(queue)={:.3}",
            s.blocks,
            per.join(", "),
            s.draft_ms / n,
            s.verify_ms / n,
            s.ctx_ms / n
        )
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in crate::engine::inkling2) const MTP_JSON: &str = r#"{"mtp_config": {"hidden_size": 2304, "num_hidden_layers": 3,
        "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
        "intermediate_size": 9216, "q_bias": false, "o_bias": false, "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0, "local_layer_ids": [0, 2], "sliding_window_size": 1024,
        "block_size": 8, "markov_rank": 256, "markov_head_type": "rnn_hidden",
        "target_layer_ids": [5, 23, 41, 48]}}"#;

    fn mini_dims(rows: u64) -> IkDims {
        let local: Vec<String> = (0..24u32)
            .filter(|l| (l + 1) % 6 != 0)
            .map(|l| l.to_string())
            .collect();
        let json = format!(
            r#"{{"architectures":["Inkling2LoopForConditionalGeneration"],"model_type":"inkling2_loop","eos_token_id":200006,
            "text_config":{{"model_type":"inkling2_loop_text","hidden_size":2304,"num_hidden_layers":24,"vocab_size":201024,
            "num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,"d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,
            "log_scaling_alpha":0.1,"rms_norm_eps":1e-06,"qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,
            "local_layer_ids":[{}],"sconv_kernel_size":4,"unpadded_vocab_size":200058,"final_logit_softcapping":30.0,
            "sliding_window_size":1024,"n_layers_per_attn_res_block":6,"n_routed_experts":128,"num_experts_per_tok":8,
            "intermediate_size":1152,"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"route_scale":8.0,
            "loop_config":{{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}}}}"#,
            local.join(",")
        );
        IkDims::from_spec(&ModelSpec::from_config_json(&json).unwrap(), rows).unwrap()
    }

    #[test]
    fn config_and_taps_of_the_mini() {
        let c = MtpConfig::from_config_json(MTP_JSON).unwrap();
        assert_eq!(
            (c.hid, c.nh, c.nkv, c.ff, c.block, c.rank),
            (2304, 24, 8, 9216, 8, 256)
        );
        assert_eq!(c.local, vec![true, false, true]);
        let d = mini_dims(256);
        let taps = c.check_target(&d).unwrap();
        // the inputs of applications 5, 23, 41 (the outputs of 4, 22, 40) and the final norm output
        assert_eq!(
            taps,
            [
                MtpTap::Source(5),
                MtpTap::Source(23),
                MtpTap::Source(41),
                MtpTap::Final
            ]
        );
        assert_eq!(taps[1].step_name(), "A22_out");
        assert_eq!(taps[3].step_name(), "h_final");
        let bad = MTP_JSON.replace("rnn_hidden", "linear");
        assert!(MtpConfig::from_config_json(&bad).is_err());
    }

    #[test]
    fn the_count_of_layers_is_bounded() {
        crate::model_spec::assert_layers_bounded(MTP_JSON, r#""num_hidden_layers": 3"#, |t| {
            MtpConfig::from_config_json(t).map(|c| c.local.len() as u64)
        });
    }

    #[test]
    fn absurd_drafter_sizes_are_refused_not_overflowed() {
        let c = MtpConfig::from_config_json(MTP_JSON).unwrap();
        assert!(c.clone().validate().is_ok());
        let mut big = c.clone();
        big.nh = u64::MAX / 64 * 8;
        big.nkv = 8;
        assert!(big.validate().unwrap_err().contains("num_attention_heads"));
        let mut big = c.clone();
        big.ff = (MTP_DIM_MAX + 128) / 128 * 128;
        assert!(big.validate().unwrap_err().contains("intermediate_size"));
        let mut big = c;
        big.hid = 1 << 40;
        assert!(big.validate().unwrap_err().contains("hidden_size"));
    }

    #[test]
    fn geometry_and_plan_of_the_mini() {
        let c = MtpConfig::from_config_json(MTP_JSON).unwrap();
        let d = mini_dims(256);
        let g = MtpGeom::new(c.clone(), &d, 262144, 256).unwrap();
        // the ring holds the window beside the widest context pass
        assert!(g.ring >= 1024 + 256 && g.ring.is_power_of_two());
        // a window no ring holds is refused, and one that overflows u64 beside the pass too
        for window in [1 << 50, u64::MAX - 100, u64::MAX] {
            let wide = MtpConfig {
                window,
                ..c.clone()
            };
            let e = MtpGeom::new(wide, &d, 262144, 256).unwrap_err();
            assert!(e.contains("no context ring holds"), "{e}");
        }
        assert_eq!(g.drafts(7), 7);
        assert_eq!(g.drafts(15), 7);
        assert_eq!(g.drafts(3), 3);
        let p = MtpPlan::build(&g);
        // the global layer's cache: 8 heads x 128 channels x K and V x 2 bytes per position
        assert_eq!(
            p.state["mts_L1_k"] + p.state["mts_L1_v"],
            2 * 8 * 128 * 2 * 262144
        );
        assert_eq!(p.state["mts_L0_k"], 128 * g.ring * 8 * 2);
        assert!(p.weights.contains_key("mtw_fold") && p.weights.contains_key("mtw_L2_Wgu"));
        assert!(!p.acts.contains_key("W_head") && !p.weights.contains_key("W_head"));
        assert!(!p.acts.keys().any(|n| n.starts_with("mti_")));
        let w = p.weights_bytes();
        assert!(w > 700_000_000 && w < 800_000_000, "weights {w}");
    }

    #[test]
    #[ignore = "needs GAUDIUM_INKLING2_DIR with config.json and mtp.safetensors"]
    fn every_planned_weight_packs_to_its_size() {
        let dir = std::path::PathBuf::from(std::env::var_os("GAUDIUM_INKLING2_DIR").expect("set GAUDIUM_INKLING2_DIR"));
        let c =
            MtpConfig::from_config_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let d = mini_dims(256);
        let g = MtpGeom::new(c, &d, 8192, 256).unwrap();
        let st = SafetensorsStore::open_file(dir.join(MTP_FILE)).unwrap();
        let src = StMtp(&st);
        let pk = MtpPacker::new(&src, &g);
        let p = MtpPlan::build(&g);
        for (name, &bytes) in &p.weights {
            match pk.pack(name).unwrap() {
                Some(v) => assert_eq!(v.len() as u64, bytes, "{name}"),
                None => assert!(computed(name), "{name}"),
            }
        }
        // the mixes' weights are a softmax per row
        let a = pk.alpha().unwrap();
        for r in 0..4 {
            assert!((a[4 * r..4 * r + 4].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        }
        // a value row of the context projection is stored in the split order of its head
        let wkvc = pk.pack("mtw_L0_Wkvc").unwrap().unwrap();
        let v = st
            .tensor_bytes("layers.0.self_attn.v_proj_ctx.weight")
            .unwrap()
            .unwrap();
        let rb = 2304 * 2;
        let base = 1024 * rb;
        assert_eq!(&wkvc[base + rb..base + 2 * rb], &v[2 * rb..3 * rb]);
        assert_eq!(&wkvc[base + 64 * rb..base + 65 * rb], &v[rb..2 * rb]);
    }

    #[test]
    fn layouts() {
        assert_eq!(
            (
                split_perm(0),
                split_perm(1),
                split_perm(63),
                split_perm(64),
                split_perm(127)
            ),
            (0, 2, 126, 1, 127)
        );
        let t = rope_table(1.0e6, 1, 3);
        // column 0 is the zero angle; lane 1 of v1 is frequency 2, lane 32 frequency 0 again
        assert_eq!((t[0], t[128]), (1.0, 0.0));
        let f2 = 1.0e6f64.powf(-4.0 / 128.0);
        assert!((t[256 + 1] as f64 - f2.cos()).abs() < 1e-7);
        assert!((t[256 + 128 + 1] as f64 - f2.sin()).abs() < 1e-7);
        assert_eq!(t[256 + 32], 1.0f64.cos() as f32);
        // the two levels compose to the angle of the position
        let (hi, lo) = (rope_table(1.0e6, 256, 4), rope_table(1.0e6, 1, 256));
        let (pos, lane) = (3 * 256 + 17, 64 + 5);
        let (h, l) = (pos / 256, pos % 256);
        let c = hi[h * 256 + lane] * lo[l * 256 + lane]
            - hi[h * 256 + 128 + lane] * lo[l * 256 + 128 + lane];
        let f = 1.0e6f64.powf(-(2.0 * 11.0) / 128.0);
        assert!((c as f64 - (pos as f64 * f).cos()).abs() < 1e-6);
    }

    #[test]
    fn sampled_block_graph_aligns_positions_and_keeps_plan_unchanged() {
        let c = MtpConfig::from_config_json(MTP_JSON).unwrap();
        let d = mini_dims(256);
        let g = MtpGeom::new(c, &d, 8192, 256).unwrap();
        let greedy = build_block_graph(&g, 1, &[]);
        let samp = build_block_graph_samp(&g, 1, &[]);
        assert_ne!(greedy.fingerprint("x"), samp.fingerprint("x"));

        let g_names: Vec<String> = greedy.persistent_tensor_specs().into_iter().map(|t| t.0).collect();
        let s_names: Vec<String> = samp.persistent_tensor_specs().into_iter().map(|t| t.0).collect();
        let mut extra: Vec<&str> = s_names
            .iter()
            .filter(|n| !g_names.contains(n))
            .map(String::as_str)
            .collect();
        extra.sort_unstable();
        assert_eq!(extra, ["samp_f", "samp_i", "samp_rsel"]);

        let views = samp.node_io_views();
        assert!(views.iter().any(|n| n.guid == "gaudium_ik_mcap"));
        assert!(!views.iter().any(|n| n.guid == "gaudium_ik_margmax"));
        let gums: Vec<_> = views
            .iter()
            .filter(|n| n.guid == "gaudium_samp_gumbel")
            .collect();
        assert_eq!(gums.len(), (g.c.block - 1) as usize);
        for gum in gums {
            assert_eq!(gum.inputs[2].name, "mt_ctl");
        }
    }

    #[test]
    fn fp8_layers_and_head_graphs_and_site_validation() {
        let c = MtpConfig::from_config_json(MTP_JSON).unwrap();
        let d = mini_dims(256);
        let g_bf = MtpGeom::new(c.clone(), &d, 8192, 256).unwrap();
        let g_layers = MtpGeom::new(c.clone(), &d, 8192, 256)
            .unwrap()
            .with_fp8(true, false);
        let g_both = MtpGeom::new(c, &d, 8192, 256)
            .unwrap()
            .with_fp8(true, true);

        let p_bf = MtpPlan::build(&g_bf);
        let p_layers = MtpPlan::build(&g_layers);
        let p_both = MtpPlan::build(&g_both);

        assert!(p_layers.weights_bytes() < p_bf.weights_bytes());
        assert!(!p_layers.weights.contains_key("mtw_W_head"));
        assert!(p_layers.weights.contains_key("mtw_L0_Wq_scale"));
        assert!(p_layers.weights.contains_key("mt_c0_cs"));
        assert!(p_layers.weights.contains_key("mt_L0_a_cs"));
        assert!(p_both.weights.contains_key("mtw_W_head"));
        assert!(p_both.weights.contains_key("mtw_W_head_scale"));
        assert!(p_both.weights.contains_key("mt_z_cs"));
        assert!(p_both.weights.contains_key("mt_z_sa"));

        let ctx_gb = build_ctx_graph(&g_layers, 8, &[]);
        let mut ctx_flip = build_ctx_graph(&g_layers, 8, &[]);
        ctx_flip.set_noreuse(false);
        assert!(ctx_gb.fp8_weights() && ctx_gb.fingerprint("d") != ctx_flip.fingerprint("d"));
        let blk_h16 = build_block_graph(&g_layers, 1, &[]);
        let mut blk_flip = build_block_graph(&g_layers, 1, &[]);
        blk_flip.set_noreuse(false);
        assert!(blk_h16.fp8_weights() && blk_h16.fingerprint("d") != blk_flip.fingerprint("d"));
        let specs_h16: BTreeMap<String, SynDataType> = blk_h16
            .persistent_tensor_specs()
            .into_iter()
            .map(|(n, dt, _, _)| (n, dt))
            .collect();
        assert_eq!(specs_h16["mtw_L0_Wq"], SynDataType::Fp8_143);
        assert_eq!(specs_h16["W_head"], SynDataType::Bf16);
        assert!(!specs_h16.contains_key("mtw_W_head"));

        let blk_h8 = build_block_graph(&g_both, 1, &[]);
        let specs_h8: BTreeMap<String, SynDataType> = blk_h8
            .persistent_tensor_specs()
            .into_iter()
            .map(|(n, dt, _, _)| (n, dt))
            .collect();
        assert_eq!(specs_h8["mtw_W_head"], SynDataType::Fp8_143);

        let mut act = BTreeMap::new();
        for s in required_mtp_sites(&g_both) {
            act.insert(
                s,
                ActScale {
                    k: 1,
                    amax: 1.0,
                    rms: 0.2,
                },
            );
        }
        assert!(!required_mtp_sites(&g_layers).contains(&"mt_z".to_string()));
        assert!(required_mtp_sites(&g_both).contains(&"mt_z".to_string()));
        check_mtp_act_table(&g_both, &act, std::path::Path::new("/tmp/mtp.txt")).unwrap();
        act.remove("mt_z");
        check_mtp_act_table(&g_layers, &act, std::path::Path::new("/tmp/mtp.txt")).unwrap();
        assert!(check_mtp_act_table(&g_both, &act, std::path::Path::new("/tmp/mtp.txt")).is_err());
    }
}
