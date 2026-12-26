//! DFlash2 block drafter on the card (checkpoints of the `DFlash2DraftModel` family: a small
//! non-causal transformer with two-tap dynamic convolutions and a codebook candidate selector).
//!
//! The drafter never embeds or runs the context tokens: it reads the target's own residual stream.
//! What one draft block computes, for an anchor token at position `p` and `block - 1` mask rows:
//! - **context** (incremental): per drafter layer, K/V of `hidden_norm(fc(concat(target taps)))`
//!   for the target rows the verify just produced, written to the layer's context cache
//!   (`gaudium_df_ctx`: per-head key norm, RoPE at the row's position, cache slot of the row);
//! - **block pass**: `[anchor, mask ..]` embedded with the target's table through `nl` layers. A
//!   layer wraps both its attention and its MLP in a dynamic grouped convolution over the block
//!   rows (`gaudium_df_conv`: per row and 16-channel group, coefficients projected from the
//!   normalised layer input, one tap on the row itself and one on the row before it), and attends
//!   to the context cache inside a sliding window plus every row of the block, in both directions
//!   (`gaudium_df_softmax`: one softmax over the two key sets);
//! - **head**: final norm, the target's `lm_head`, top-16 per row (`gaudium_df_topk1/2`), the
//!   selector lattice `unary[c] + <pred[prev] * h, succ[c]>` over consecutive rows
//!   (`gaudium_df_score`) and the greedy walk through it (`gaudium_df_walk`).
//!
//! The drafter only proposes: the verify decides every token, so nothing here affects exactness.
//!
//! Vision: the context is the target's residual stream, so an image position contributes what the
//! target computed from its vision embedding (never a pad-token embedding), and the block ids are
//! generated tokens and masks only. The drafter's RoPE rows are addressed and rotated by KV slot
//! on both sides of its attention (`packer_dflash2::rope128_rows`), so its offsets are slot
//! distances, also behind an image. Checked by the vision regression suite (`--vision-suite`).
//!
//! Geometry (block size, taps, mask id, conv layout, selector rank, window) comes from the
//! checkpoint's `config.json`; anything the device graph does not implement fails at load.

use std::borrow::Cow;
use std::path::Path;

use super::super::*;
use super::dspine::{append_fp8_linear, cat_slot_cols, fp8_matrix_of, fp8_site, packed_rows, split_slot_cols, CtxSlot, StepSlot};
use crate::json::{parse_json, JsonValue};
use crate::verified::{ds_ctx_rows, ds_ring_pick};

#[path = "packer_dflash2.rs"]
pub(crate) mod packer_dflash2;

/// Kernel ELFs of the drafter passes.
pub const DFLASH2_ELFS: &[&str] = &[
    "GAUDIUM_DFCONV_ELF",
    "GAUDIUM_DFAPREP_ELF",
    "GAUDIUM_DFCTX_ELF",
    "GAUDIUM_DFSOFT_ELF",
    "GAUDIUM_DFPOST_ELF",
    "GAUDIUM_DFTOPK1_ELF",
    "GAUDIUM_DFTOPK2_ELF",
    "GAUDIUM_DFSCORE_ELF",
    "GAUDIUM_DFWALK_ELF",
    "GAUDIUM_DFIDS_ELF",
    "GAUDIUM_DFNEXT_ELF",
];

/// Kernel ELFs of the ring form of the context caches ([`DFlash2Cfg::ring`]): the ring write it
/// shares with the other block drafter (step glue library) and its own block softmax
/// (speculation glue library).
pub const DFLASH2_RING_ELFS: &[&str] = &["GAUDIUM_DSCTXR_ELF", "GAUDIUM_DFSOFTR_ELF"];

/// Kernel ELFs of the batched steps of several lanes: the convolution over blocks side by side
/// (speculation glue library).
pub const DFLASH2_LANE_ELFS: &[&str] = &["GAUDIUM_DFCONVB_ELF"];

/// Drafter attention head dim fixed by the block-attention kernels (128).
/// Head counts (`n_heads`, `n_kv_heads`) come from `config.json` and are validated via
/// `core::qwen4::validate_dflash2_heads` (supported builds: 32Q/8KV default and 16Q/2KV `g2q8`).
const D_DH: u64 = 128;
/// Candidates per row and selector rank fixed by the top-k / score / walk kernels.
const TOPK: u64 = 16;
const RANK: u64 = 256;
/// Vocabulary chunks of the two-stage top-16 kernels.
const TOPK_CH: u64 = 32;
/// Block rows the conv / softmax / walk kernels were validated for.
const BLOCK: u64 = 8;
/// Channels per convolution group and taps per side fixed by the conv kernel.
const CONV_GROUP: u64 = 16;
const CONV_TAPS: u64 = 2;
/// Rows the RoPE tables carry past the context so a block starting near its end stays in range.
pub use super::draft_context::ROPE_PAD;
use super::draft_context::{rope_tables, write_slots, context_inputs};
/// Window value of a checkpoint without a sliding window (no context key is ever below it).
const NO_WINDOW: u64 = (u32::MAX / 4) as u64;

/// Device tensors of the block readout's draft vocabulary: the `lm_head` rows and the
/// row -> token id table (uploaded by [`DFlash2::upload_draft_vocab`], not by the weight loop).
pub const DV_HEAD: &str = "df_W_lmd";
pub const DV_IDS: &str = "df_dv_ids";

/// The checkpoint contract read from `<draft dir>/config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2Cfg {
    /// Block rows: the anchor plus `block - 1` drafts.
    pub block: u64,
    pub nl: usize,
    /// Width of a convolution's coefficient projection: 2 sides x 2 taps x `hidden / 16` groups.
    pub kp: u64,
    pub mask_id: i32,
    /// Sliding window of the context attention in positions.
    pub window: u64,
    pub rope_theta: f64,
    /// Target layers whose output residual feeds the drafter's context.
    pub taps: Vec<usize>,
    pub hidden: u64,
    pub intermediate: u64,
    pub vocab: u64,
    pub n_heads: u64,
    pub n_kv_heads: u64,
    /// True when the block attends causally inside the draft block (`gaudium_ds_softmax` /
    /// `gaudium_ds_softr`, e.g. `Qwen4-35B-A3B-Dflash2`); false for bidirectional blocks.
    pub is_causal: bool,
    /// Run option, not part of the checkpoint: rows of the block readout's draft vocabulary
    /// (`df_W_lmd`, a copy of those `lm_head` rows; 0 = the full `lm_head`).
    pub nvd: u64,
    /// Run option, not part of the checkpoint: the layers' large matrices ([`fp8_matrix_of`]) run in
    /// FP8, with input scales from the weights ([`crate::engine::draft_scales`]).
    pub fp8: bool,
    /// Run option, not part of the checkpoint: rows of the context caches' rings (slot =
    /// position mod `ring`; 0 = linear caches with one row per context position). A ring makes
    /// the drafter's block attention cost what its window costs, whatever the engine's context.
    pub ring: u64,
    /// Run option, not part of the checkpoint: prompt-lookup rows a step appends to the block's ids.
    pub lookup: super::lookup::LookupOpts,
}

impl DFlash2Cfg {
    /// Query projection width (`n_heads * 128`, verified `q4_dflash2_proj_dim`).
    pub fn q_dim(&self) -> u64 {
        crate::core::qwen4::dflash2_proj_dim(self.n_heads, D_DH)
            .expect("DFlash2 head counts are checked in from_json")
    }

    /// Key/value projection width (`n_kv_heads * 128`, verified `q4_dflash2_proj_dim`).
    pub fn kv_dim(&self) -> u64 {
        crate::core::qwen4::dflash2_proj_dim(self.n_kv_heads, D_DH)
            .expect("DFlash2 head counts are checked in from_json")
    }

    /// Query heads per KV group (`n_heads / n_kv_heads`, verified `q4_attn_group`).
    pub fn gq(&self) -> u64 {
        crate::core::qwen4::attn_group(self.n_heads, self.n_kv_heads)
    }

    /// Extra kernel ELFs required beyond [`DFLASH2_ELFS`] for this drafter's head geometry or
    /// causal block softmax.
    pub fn extra_elfs(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.n_heads == 16 && self.n_kv_heads == 2 {
            out.push("GAUDIUM_DFAPREP_G2Q8_ELF");
            out.push("GAUDIUM_DFPOST_G2Q8_ELF");
        }
        if self.is_causal {
            out.push("GAUDIUM_DSSOFT_ELF");
            if self.ring > 0 {
                out.push("GAUDIUM_DSSOFTR_ELF");
            }
        }
        out
    }

    /// Ids a step hands to the next one: the block's, then the lookup rows.
    pub fn step_ids(&self) -> u64 {
        crate::verified::ds_step_ids(self.block, self.lookup.rows)
    }

    /// Whether the checkpoint in `dir` is a drafter of this kind, readable or not. A DSpine
    /// checkpoint has a `dflash_config` too: the block convolutions and the candidate selector
    /// are this drafter's own.
    // TODO(rusty-bends-overhaul): no checkpoint is taken for both a DSpine and a DFlash2 drafter.
    pub fn names_itself(dir: &Path) -> bool {
        crate::gguf::dflash2::is_dflash_gguf(dir)
            || std::fs::read_to_string(dir.join("config.json"))
                .ok()
                .and_then(|text| parse_json(&text).ok())
                .and_then(|j| {
                    let own = j.get("dflash_config")?;
                    Some(own.get("conv_group_size").is_some() || own.get("selector_rank").is_some())
                })
                .unwrap_or(false)
    }

    /// The configuration of the drafter at `dir` as [`DFlash2::open`] reads it: a checkpoint
    /// directory's `config.json`, or the metadata of a GGUF drafter (a file or a directory of
    /// one). What a server plans for the drafter (its block, the lookup step) comes from here.
    pub fn of_drafter(dir: &Path) -> Result<Self, String> {
        let text = if crate::gguf::dflash2::is_dflash_gguf(dir) {
            crate::gguf::dflash2::config_text(dir).map_err(|e| format!("drafter GGUF {}: {e}", dir.display()))?
        } else {
            std::fs::read_to_string(dir.join("config.json"))
                .map_err(|e| format!("read {}/config.json: {e}", dir.display()))?
        };
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let j = parse_json(text).map_err(|e| format!("dflash2 config: {e}"))?;
        let fail = |m: &str| format!("dflash2 config: {m}");
        let num = |o: &JsonValue, k: &str| -> Result<u64, String> {
            o.get(k)
                .and_then(JsonValue::as_u64)
                .ok_or_else(|| format!("dflash2 config: missing integer '{k}'"))
        };
        let dc = j
            .get("dflash_config")
            .ok_or_else(|| fail("missing dflash_config"))?;
        if dc.get("conv_group_size").is_none() || dc.get("selector_rank").is_none() {
            return Err(fail(
                "no convolutions / candidate selector (a block drafter of another form is not this drafter)",
            ));
        }
        if num(dc, "conv_group_size")? != CONV_GROUP || num(dc, "conv_kernel_size")? != CONV_TAPS {
            return Err(fail(
                "conv layout must be groups of 16 channels with 2 taps (fixed in the conv kernel)",
            ));
        }
        if num(dc, "selector_rank")? != RANK || num(dc, "selector_top_k")? != TOPK {
            return Err(fail(
                "selector must be rank 256 over the top 16 (fixed in the score / walk kernels)",
            ));
        }
        let block = num(dc, "block_size")?;
        if block != BLOCK {
            return Err(fail(
                "block_size must be 8 (the block kernels draft 8 rows)",
            ));
        }
        let is_causal = j
            .get("is_causal")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let nl = num(&j, "num_hidden_layers")? as usize;
        if let Some(lt) = j.get("layer_types").and_then(JsonValue::as_array) {
            if lt.len() != nl || lt.iter().any(|v| v.as_str() != Some("sliding_attention")) {
                return Err(fail("every layer must be of type sliding_attention"));
            }
        }
        let n_heads = num(&j, "num_attention_heads")?;
        let n_kv_heads = num(&j, "num_key_value_heads")?;
        let head_dim = num(&j, "head_dim")?;
        crate::core::qwen4::validate_dflash2_heads(n_heads, n_kv_heads, head_dim)
            .map_err(|e| fail(&e))?;
        if !matches!((n_heads, n_kv_heads), (32, 8) | (16, 2)) {
            return Err(fail(
                "drafter attention head build must be 32/8 (default) or 16/2 (g2q8)",
            ));
        }
        if crate::core::qwen4::dflash2_proj_dim(n_heads, D_DH).is_none()
            || crate::core::qwen4::dflash2_proj_dim(n_kv_heads, D_DH).is_none()
        {
            return Err(fail("attention projection width overflows"));
        }
        let eps = j
            .get("rms_norm_eps")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0);
        if (eps - 1e-6).abs() > 1e-12 {
            return Err(fail("rms_norm_eps must be 1e-6 (fixed in the kernels)"));
        }
        let taps: Vec<usize> = dc
            .get("target_layer_ids")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| fail("missing dflash_config.target_layer_ids"))?
            .iter()
            .filter_map(|v| v.as_u64().map(|x| x as usize))
            .collect();
        let window = match j.get("use_sliding_window").and_then(JsonValue::as_bool) {
            Some(false) => NO_WINDOW,
            _ => j
                .get("sliding_window")
                .and_then(JsonValue::as_u64)
                .unwrap_or(NO_WINDOW),
        };
        let rope_theta = j
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| j.get("rope_theta"))
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| fail("missing rope_theta"))?;
        let hidden = num(&j, "hidden_size")?;
        let cfg = Self {
            block,
            nl,
            kp: hidden / CONV_GROUP * 2 * CONV_TAPS,
            mask_id: num(dc, "mask_token_id")? as i32,
            window,
            rope_theta,
            taps,
            hidden,
            intermediate: num(&j, "intermediate_size")?,
            vocab: num(&j, "vocab_size")?,
            n_heads,
            n_kv_heads,
            is_causal,
            nvd: 0,
            fp8: false,
            ring: 0,
            lookup: Default::default(),
        };
        if cfg.taps.is_empty() || cfg.nl == 0 || cfg.window <= cfg.block {
            return Err(fail("taps / layers / window layout"));
        }
        Ok(cfg)
    }

    /// Rows of a context cache in an engine of `lmax` context positions: the ring's when the
    /// context is kept as rings, else one row per position.
    pub fn ctx_rows(&self, lmax: u64) -> u64 {
        ds_ctx_rows(self.ring, lmax)
    }

    /// Chooses the form of the context caches for an engine of `lmax` positions whose context
    /// passes write at most `pass_rows` rows: rings when the checkpoint's window is bounded, the
    /// ring kernels are there (`have_ring`) and a ring is smaller than a linear cache.
    pub fn plan_context(&mut self, lmax: u64, pass_rows: u64, have_ring: bool) {
        let rows = super::dspine::ring_rows(self.window.min(lmax), pass_rows.max(self.block));
        self.ring = ds_ring_pick(have_ring, self.window, lmax, rows);
    }

    /// The drafter reads the target's hidden states and shares its embedding table and `lm_head`.
    pub fn check_target(&self, spec: &ModelSpec) -> Result<(), String> {
        if self.hidden != spec.hidden || self.vocab != spec.vocab {
            return Err(format!(
                "dflash2: drafter dims (hidden {}, vocab {}) differ from the target's ({}, {})",
                self.hidden, self.vocab, spec.hidden, spec.vocab
            ));
        }
        if !self.hidden.is_multiple_of(128) || !self.vocab.is_multiple_of(128) {
            return Err(
                "dflash2: hidden and vocab must be multiples of 128 (conv / top-16 kernels)".into(),
            );
        }
        if self.mask_id < 0 || self.mask_id as u64 >= spec.vocab {
            return Err(format!(
                "dflash2: mask_token_id {} outside the target's vocabulary",
                self.mask_id
            ));
        }
        let taps_u64: Vec<u64> = self.taps.iter().map(|&t| t as u64).collect();
        crate::core::qwen4::validate_dflash2_taps(&taps_u64, spec.n_layers)?;
        let n = spec.n_layers as usize;
        if self.taps.iter().any(|&t| t + 1 >= n) {
            return Err(format!(
                "dflash2: target_layer_ids {:?} must lie below the target's last layer ({n} layers)",
                self.taps
            ));
        }
        Ok(())
    }
}

/// Input sites of a layer's FP8 products, in the order of [`crate::engine::draft_scales::Layer::scales`]:
/// behind the attention's convolution (q / k / v), the attention output, behind the MLP's convolution
/// (gate / up) and the gated product (down).
const FP8_SITES: [&str; 4] = ["hc", "core", "h2c", "m"];

/// `ds_D<l>_<site>_cs` or `_sa`: the layer, the site of [`FP8_SITES`] and whether it is the inverse.
fn fp8_input_scale(name: &str) -> Option<(usize, usize, bool)> {
    let (l, what) = drafter_layer_suffix(name.strip_prefix("ds_")?)?;
    let (site, way) = what.rsplit_once('_')?;
    let inverse = match way {
        "cs" => false,
        "sa" => true,
        _ => return None,
    };
    Some((l, FP8_SITES.iter().position(|s| *s == site)?, inverse))
}

fn drafter_layer_suffix(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix('D')?;
    let sep = rest.find('_')?;
    if sep == 0 || !rest[..sep].bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some((rest[..sep].parse().ok()?, &rest[sep + 1..]))
}

/// Context caches of the drafter: zeroed per request, planned as KV.
pub fn is_drafter_kv(name: &str) -> bool {
    drafter_layer_suffix(name).is_some_and(|(_, s)| s == "kcache" || s == "vcache")
}

/// Tensors uploaded once from the checkpoint (or computed from its config).
pub fn is_drafter_weight(name: &str) -> bool {
    if matches!(
        name,
        "df_W_fc"
            | "df_w_hn"
            | "df_w_final"
            | "df_W_hp"
            | "df_pred"
            | "df_succ"
            | "df_nofix"
            | "rope128_c"
            | "rope128_s"
    ) {
        return true;
    }
    if fp8_input_scale(name).is_some() {
        return true;
    }
    drafter_layer_suffix(name).is_some_and(|(_, s)| {
        fp8_matrix_of(s).is_some() || matches!(
            s,
            "w_in"
                | "w_post"
                | "W_q"
                | "W_k"
                | "W_v"
                | "W_o"
                | "W_gate"
                | "W_up"
                | "W_down"
                | "W_ac"
                | "W_mc"
                | "qn_w"
                | "kn_w"
                | "ac_base0"
                | "ac_base1"
                | "mc_base0"
                | "mc_base1"
        )
    })
}

// ============================================================================
// Graph passes
// ============================================================================

fn d_rmsnorm(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    y_name: &str,
    hid: u64,
    t: u64,
) -> TensorId {
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[hid]);
    let y = gb.add_intermediate(y_name, SynDataType::Bf16, &[hid, t]);
    let ir = gb.add_intermediate(format!("{y_name}_ir"), SynDataType::Float, &[1, t]);
    gb.op_rms_norm_bf16(format!("{y_name}_norm"), x, w, y, ir, 1e-6, false);
    y
}

/// A convolution's coefficients for `t` rows: the kernel projection of `h` as f32 `{kp, t}`
/// (the projection's bf16 result converted, as the checkpoint's own arithmetic rounds it).
fn conv_coef(
    gb: &mut GraphBuilder,
    dc: &DFlash2Cfg,
    h: TensorId,
    w_name: &str,
    y_name: &str,
    t: u64,
) -> TensorId {
    let cb = add_linear_bf16_interm(gb, h, w_name, dc.hidden, dc.kp, t, &format!("{y_name}_bf"));
    let y = gb.add_intermediate(y_name, SynDataType::Float, &[dc.kp, t]);
    // ns_CastKernel::Params { round_mode = CAST_ROUND_HALF_NE (0) }
    gb.add_node(
        "cast_bf16_to_f32",
        format!("{y_name}_cast"),
        &[cb],
        &[y],
        &u32_params(&[0u32]),
    );
    y
}

/// The rows of a draft block at which the convolution's block kernel restarts its second tap, or
/// `None` when the `t` rows are one block (`t <= block`), the plain kernel's case. The kernel's
/// block is never 0 (it would never start a block again) and fits its u32 scalar.
// TODO(rusty-bends-overhaul): conv_blocks(t, b) = Some(k) iff t > b, and then 1 <= k and k = b when 1 <= b <= u32::MAX
fn conv_blocks(t: u64, block: u64) -> Option<u32> {
    (t > block).then(|| u32::try_from(block.max(1)).unwrap_or(u32::MAX))
}

/// `y = conv(x)` with side `side` of the coefficients (0 = before the sublayer, 1 = after it):
/// `y[t, c] = (base[0][c] + coef[t, 0, c / 16]) x[t, c] + (base[1][c] + coef[t, 1, c / 16]) x[t - 1, c]`,
/// the second tap absent on a block's first row (`t` rows are blocks of [`DFlash2Cfg::block`]).
#[allow(clippy::too_many_arguments)]
fn conv(
    gb: &mut GraphBuilder,
    dc: &DFlash2Cfg,
    x: TensorId,
    coef: TensorId,
    base_name: &str,
    side: u64,
    y_name: &str,
    t: u64,
) -> TensorId {
    // several blocks side by side: the kernel that starts a block every `dc.block` rows
    let blocks = conv_blocks(t, dc.block);
    let base = gb.get_or_add_persistent_tensor(
        format!("{base_name}{side}"),
        SynDataType::Float,
        &[dc.hidden, 2],
    );
    let y = gb.add_intermediate(y_name, SynDataType::Bf16, &[dc.hidden, t]);
    // scalars: coefficient offset of this side, offset of the second tap inside a side (and the
    // rows of a block)
    let mut params = vec![(side * dc.kp / 2) as u32, (dc.kp / 4) as u32];
    if let Some(blk) = blocks {
        params.push(blk);
    }
    gb.add_node(
        if blocks.is_some() {
            "gaudium_df_convb"
        } else {
            "gaudium_df_conv"
        },
        format!("{y_name}_conv"),
        &[x, coef, base],
        &[y],
        &u32_params(&params),
    );
    y
}

/// Context K/V of every drafter layer for `t` target rows (`hs[i]` = output residual of tap `i`).
#[allow(clippy::too_many_arguments)]
pub fn append_ctx_pass(
    gb: &mut GraphBuilder,
    dc: &DFlash2Cfg,
    hs: &[TensorId],
    t: u64,
    cursor: TensorId,
    depth: TensorId,
    fix: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    lmax: u64,
) {
    let slot = CtxSlot {
        pfx: String::new(),
        t,
        cursor,
        fix,
    };
    append_ctx_pass_slots(gb, dc, hs, &[slot], depth, rope_c, rope_s, lmax);
}

/// The context pass of several slots in one launch (`hs[i]` = tap `i` over every slot's rows,
/// slot by slot): the projections run once over all rows, so each weight is read once; each
/// slot's K/V rows are then written to its own lane's caches at its own cursor. With one slot
/// without a prefix this is the single-stream pass.
#[allow(clippy::too_many_arguments)]
pub fn append_ctx_pass_slots(
    gb: &mut GraphBuilder,
    dc: &DFlash2Cfg,
    hs: &[TensorId],
    slots: &[CtxSlot],
    depth: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    lmax: u64,
) {
    let hid = dc.hidden;
    let fci = hid * hs.len() as u64;
    let widths: Vec<u64> = slots.iter().map(|s| s.t).collect();
    let t = packed_rows(&widths);
    let cat = gb.add_intermediate("ctx_cat", SynDataType::Bf16, &[fci, t]);
    gb.op_concat("ctx_concat", hs, cat, 0);
    let f = add_linear_bf16_interm(gb, cat, "df_W_fc", fci, hid, t, "ctx_f");
    let cn = d_rmsnorm(gb, f, "df_w_hn", "ctx_cn", hid, t);
    let rows = dc.ctx_rows(lmax);
    let nkv = dc.n_kv_heads;
    let kvd = dc.kv_dim();
    for l in 0..dc.nl {
        let lp = format!("D{l}_");
        let proj = |gb: &mut GraphBuilder, what: &str| {
            let x = add_linear_bf16_interm(
                gb,
                cn,
                &format!("{lp}W_{what}"),
                hid,
                kvd,
                t,
                &format!("ctx_{lp}{what}"),
            );
            split_slot_cols(
                gb,
                x,
                SynDataType::Bf16,
                kvd,
                &widths,
                &format!("ctx_{lp}{what}_split"),
                |j| format!("{}ctx_{lp}{what}", slots[j].pfx),
            )
        };
        let kcs = proj(gb, "k");
        let vcs = proj(gb, "v");
        let kn_w =
            gb.get_or_add_persistent_tensor(format!("{lp}kn_w"), SynDataType::Float, &[D_DH]);
        write_slots(
            gb, slots, &lp, &kcs, &vcs, kn_w, rope_c, rope_s, depth, rows,
            nkv, D_DH, dc.ring > 0,
        );
    }
}

/// One slot of a block pass over several lanes in one launch: the prefix of its own tensors
/// (which also names its lane's context caches), its block's ids and position, and its context
/// bound.
#[derive(Debug, Clone)]
pub struct BlkSlot {
    pub pfx: String,
    pub ids_blk: TensorId,
    pub cur_blk: TensorId,
    pub fix: TensorId,
}

/// One drafter layer over the slots' blocks side by side: residual `x {hid, block * slots}` ->
/// the layer's output residual. The projections, the convolutions and the MLP run once over every
/// slot's rows (each weight read once); each slot's attention runs on its own block and its
/// lane's context caches. With one slot without a prefix this is the single-stream layer.
#[allow(clippy::too_many_arguments)]
fn append_layer(
    gb: &mut GraphBuilder,
    dc: &DFlash2Cfg,
    slots: &[BlkSlot],
    x: TensorId,
    l: usize,
    rope_c: TensorId,
    rope_s: TensorId,
    lmax: u64,
) -> TensorId {
    let tb = dc.block;
    let widths = vec![tb; slots.len()];
    let t = packed_rows(&widths);
    let hid = dc.hidden;
    let inter = dc.intermediate;
    let nkv = dc.n_kv_heads;
    let qd = dc.q_dim();
    let kvd = dc.kv_dim();
    let r4 = dc.gq() * tb;
    let rows = dc.ctx_rows(lmax);
    let lp = format!("D{l}_");

    // a product of one of the layer's large matrices, whose input is one of `FP8_SITES`
    let linear = |gb: &mut GraphBuilder, x: TensorId, what: &str, [k, n]: [u64; 2], y: &str, site: &str| {
        let (w, y) = (format!("{lp}W_{what}"), format!("{lp}{y}"));
        if dc.fp8 {
            append_fp8_linear(gb, "", x, &w, k, n, t, &y, &fp8_site(l, site), false)
        } else {
            add_linear_bf16_interm(gb, x, &w, k, n, t, &y)
        }
    };

    // ---- attention, between the two sides of its convolution ----
    let h = d_rmsnorm(gb, x, &format!("{lp}w_in"), &format!("{lp}h"), hid, t);
    let cf = conv_coef(gb, dc, h, &format!("{lp}W_ac"), &format!("{lp}acoef"), t);
    let hc = conv(
        gb,
        dc,
        h,
        cf,
        &format!("{lp}ac_base"),
        0,
        &format!("{lp}hc"),
        t,
    );
    // a projection of the block rows, and its columns per slot
    let proj = |gb: &mut GraphBuilder, what: &str, d: u64| {
        let p = linear(gb, hc, what, [hid, d], what, "hc");
        split_slot_cols(
            gb,
            p,
            SynDataType::Bf16,
            d,
            &widths,
            &format!("{lp}{what}_split"),
            |j| format!("{}{lp}{what}", slots[j].pfx),
        )
    };
    let qs = proj(gb, "q", qd);
    let ks = proj(gb, "k", kvd);
    let vs = proj(gb, "v", kvd);
    let qn_w = gb.get_or_add_persistent_tensor(format!("{lp}qn_w"), SynDataType::Float, &[D_DH]);
    let kn_w = gb.get_or_add_persistent_tensor(format!("{lp}kn_w"), SynDataType::Float, &[D_DH]);
    // each slot's attention, stage by stage across the slots (one slot's matrix stage beside
    // another's vector stage)
    let sap = |sl: &BlkSlot| format!("{}{lp}", sl.pfx);
    let mut prep = Vec::with_capacity(slots.len());
    for (j, sl) in slots.iter().enumerate() {
        let ap = sap(sl);
        let qb = gb.add_intermediate(format!("{ap}qb"), SynDataType::Bf16, &[D_DH, r4, nkv]);
        let kblk =
            gb.add_persistent_tensor(format!("{ap}kblk"), SynDataType::Bf16, &[D_DH, 128, nkv]);
        let vblk =
            gb.add_persistent_tensor(format!("{ap}vblk"), SynDataType::Bf16, &[D_DH, 128, nkv]);
        // the prep writes the block's rows of the 128 (`GraphBuilder::mark_kept`)
        gb.mark_kept(kblk);
        gb.mark_kept(vblk);
        gb.add_node(
            "gaudium_df_attn_prep",
            format!("{ap}attn_prep"),
            &[qs[j], ks[j], vs[j], qn_w, kn_w, rope_c, rope_s, sl.cur_blk],
            &[qb, kblk, vblk],
            &[],
        );
        prep.push((qb, kblk, vblk));
    }
    let mut scs = Vec::with_capacity(slots.len());
    for (sl, &(qb, kblk, _)) in slots.iter().zip(&prep) {
        let ap = sap(sl);
        // the context keys: one row per position, or the ring of the window (`dc.ring`)
        let kcache = gb.get_or_add_persistent_tensor(
            format!("{ap}kcache"),
            SynDataType::Bf16,
            &[D_DH, rows, nkv],
        );
        let vcache = gb.get_or_add_persistent_tensor(
            format!("{ap}vcache"),
            SynDataType::Bf16,
            &[D_DH, rows, nkv],
        );
        let sc = gb.add_intermediate(format!("{ap}sc"), SynDataType::Float, &[rows, r4, nkv]);
        let sb = gb.add_intermediate(format!("{ap}sb"), SynDataType::Float, &[128, r4, nkv]);
        gb.op_batch_gemm(format!("{ap}qk_ctx"), qb, kcache, sc, false, true);
        gb.op_batch_gemm(format!("{ap}qk_blk"), qb, kblk, sb, false, true);
        scs.push((sc, sb, vcache));
    }
    let mut ps = Vec::with_capacity(slots.len());
    let soft_guid = if dc.ring > 0 {
        if dc.is_causal {
            "gaudium_ds_softr"
        } else {
            "gaudium_df_softr"
        }
    } else if dc.is_causal {
        "gaudium_ds_softmax"
    } else {
        "gaudium_df_softmax"
    };
    for (sl, &(sc, sb, _)) in slots.iter().zip(&scs) {
        let ap = sap(sl);
        let pc = gb.add_intermediate(format!("{ap}Pc"), SynDataType::Bf16, &[rows, r4, nkv]);
        let pb = gb.add_intermediate(format!("{ap}Pb"), SynDataType::Bf16, &[128, r4, nkv]);
        gb.add_node(
            soft_guid,
            format!("{ap}softmax"),
            &[sc, sb, sl.cur_blk, sl.fix],
            &[pc, pb],
            &u32_params(&[tb as u32, dc.window as u32]),
        );
        ps.push((pc, pb));
    }
    let mut aos = Vec::with_capacity(slots.len());
    for (((sl, &(pc, pb)), &(_, _, vcache)), &(_, _, vblk)) in
        slots.iter().zip(&ps).zip(&scs).zip(&prep)
    {
        let ap = sap(sl);
        let aoc = gb.add_intermediate(format!("{ap}aoc"), SynDataType::Bf16, &[D_DH, r4, nkv]);
        let aob = gb.add_intermediate(format!("{ap}aob"), SynDataType::Bf16, &[D_DH, r4, nkv]);
        let ao = gb.add_intermediate(format!("{ap}ao"), SynDataType::Bf16, &[D_DH, r4, nkv]);
        gb.op_batch_gemm(format!("{ap}pv_ctx"), pc, vcache, aoc, false, false);
        gb.op_batch_gemm(format!("{ap}pv_blk"), pb, vblk, aob, false, false);
        gb.op_add_bf16(format!("{ap}ao_add"), aoc, aob, ao);
        aos.push(ao);
    }
    let mut cores = Vec::with_capacity(slots.len());
    for (sl, &ao) in slots.iter().zip(&aos) {
        let ap = sap(sl);
        let core = gb.add_intermediate(format!("{ap}core"), SynDataType::Bf16, &[qd, tb]);
        gb.add_node(
            "gaudium_df_post",
            format!("{ap}attn_post"),
            &[ao],
            &[core],
            &[],
        );
        cores.push(core);
    }
    let core = cat_slot_cols(
        gb,
        &cores,
        SynDataType::Bf16,
        &[qd, t],
        1,
        &format!("{lp}core_all"),
    );
    let attn = linear(gb, core, "o", [qd, hid], "attn", "core");
    let attn2 = conv(
        gb,
        dc,
        attn,
        cf,
        &format!("{lp}ac_base"),
        1,
        &format!("{lp}attn2"),
        t,
    );
    let x2 = gb.add_intermediate(format!("{lp}x2"), SynDataType::Bf16, &[hid, t]);
    gb.op_add_bf16(format!("{lp}x2_add"), x, attn2, x2);

    // ---- SwiGLU MLP, between the two sides of its convolution ----
    let h2 = d_rmsnorm(gb, x2, &format!("{lp}w_post"), &format!("{lp}h2"), hid, t);
    let cm = conv_coef(gb, dc, h2, &format!("{lp}W_mc"), &format!("{lp}mcoef"), t);
    let h2c = conv(
        gb,
        dc,
        h2,
        cm,
        &format!("{lp}mc_base"),
        0,
        &format!("{lp}h2c"),
        t,
    );
    let gt = linear(gb, h2c, "gate", [hid, inter], "gate", "h2c");
    let up = linear(gb, h2c, "up", [hid, inter], "up", "h2c");
    let act = gb.add_intermediate(format!("{lp}act"), SynDataType::Bf16, &[inter, t]);
    gb.op_silu_bf16(format!("{lp}silu"), gt, act);
    let m = gb.add_intermediate(format!("{lp}m"), SynDataType::Bf16, &[inter, t]);
    gb.op_mult_bf16(format!("{lp}swiglu"), act, up, m);
    let mo = linear(gb, m, "down", [inter, hid], "mlp", "m");
    let mo2 = conv(
        gb,
        dc,
        mo,
        cm,
        &format!("{lp}mc_base"),
        1,
        &format!("{lp}mlp2"),
        t,
    );
    let out = gb.add_intermediate(format!("{lp}out"), SynDataType::Bf16, &[hid, t]);
    gb.op_add_bf16(format!("{lp}out_add"), x2, mo2, out);
    out
}

pub struct BlockOut {
    pub drafts: TensorId,
    pub alts: TensorId,
    pub alts2: TensorId,
}

/// The block `[anchor, mask x (block - 1)]` at positions `cur_blk + t` -> `block - 1` drafts.
#[allow(clippy::too_many_arguments)]
pub fn append_block_pass(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    ids_blk: TensorId,
    cur_blk: TensorId,
    fix: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    lmax: u64,
) -> BlockOut {
    let slot = BlkSlot {
        pfx: String::new(),
        ids_blk,
        cur_blk,
        fix,
    };
    append_block_pass_slots(gb, spec, dc, &[slot], rope_c, rope_s, lmax)
        .pop()
        .expect("one slot drafts one block")
}

/// The blocks of several slots in one launch, side by side (`block` rows each): the embedding,
/// the layers' matrices, the readout and the top-16 run once over every slot's rows; each slot
/// scores and walks its own lattice. One block's drafts per slot.
pub fn append_block_pass_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    slots: &[BlkSlot],
    rope_c: TensorId,
    rope_s: TensorId,
    lmax: u64,
) -> Vec<BlockOut> {
    let tb = dc.block;
    let widths = vec![tb; slots.len()];
    let t = packed_rows(&widths);
    let s = tb - 1;
    let hid = dc.hidden;
    let vocab = spec.vocab;
    let table = gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, vocab]);
    let ids: Vec<TensorId> = slots.iter().map(|sl| sl.ids_blk).collect();
    let ids = cat_slot_cols(gb, &ids, SynDataType::Int32, &[t], 0, "blk_ids_all");
    let mut x = gb.add_intermediate("blk_x0", SynDataType::Bf16, &[hid, t]);
    gb.op_gather_bf16("blk_embed", table, ids, x, 1);
    for l in 0..dc.nl {
        x = append_layer(gb, dc, slots, x, l, rope_c, rope_s, lmax);
    }
    let hf = d_rmsnorm(gb, x, "df_w_final", "blk_hf", hid, t);

    // Candidates come from the draft vocabulary when one is set (`nvd` rows of the `lm_head`;
    // the top-16 row indices map back to token ids through `df_dv_ids`); the selector tables
    // are indexed by token id either way. A token outside the subset can only cost an acceptance.
    let dv = dc.nvd > 0;
    let logits = if dv {
        add_linear_bf16_interm(gb, hf, DV_HEAD, hid, dc.nvd, t, "blk_logits")
    } else {
        // every row: the load's own readout matrix (its FP8 codes when the head runs FP8)
        crate::engine::lm_head::add_lm_head(gb, spec, hf, t, "blk_logits", false)
    };
    let pv = gb.add_intermediate("blk_pv", SynDataType::Float, &[64, TOPK_CH, t]);
    let pi = gb.add_intermediate("blk_pi", SynDataType::Int32, &[64, TOPK_CH, t]);
    gb.add_node("gaudium_df_topk1", "blk_topk1", &[logits], &[pv, pi], &[]);
    let cand_name = if dv { "blk_cand_l" } else { "blk_cand" };
    let mut cand = gb.add_intermediate(cand_name, SynDataType::Int32, &[TOPK, t]);
    let unary = gb.add_intermediate("blk_unary", SynDataType::Float, &[TOPK, t]);
    gb.add_node(
        "gaudium_df_topk2",
        "blk_topk2",
        &[pv, pi],
        &[cand, unary],
        &[],
    );
    if dv {
        cand = super::dspine::append_dv_map(gb, cand, &[TOPK, t], "blk_cand", DV_IDS, dc.nvd);
    }

    let hp = add_linear_bf16_interm(gb, hf, "df_W_hp", hid, RANK, t, "blk_hproj");
    let pred = gb.get_or_add_persistent_tensor("df_pred", SynDataType::Bf16, &[RANK, vocab]);
    let succ = gb.get_or_add_persistent_tensor("df_succ", SynDataType::Bf16, &[RANK, vocab]);
    // the candidates, their logits and the projection of each slot's own rows
    let name = |what: &'static str| move |j: usize| format!("{}{what}", slots[j].pfx);
    let cands = split_slot_cols(gb, cand, SynDataType::Int32, TOPK, &widths, "blk_cand_split", name("blk_cand"));
    let unaries = split_slot_cols(gb, unary, SynDataType::Float, TOPK, &widths, "blk_unary_split", name("blk_unary"));
    let hps = split_slot_cols(gb, hp, SynDataType::Bf16, RANK, &widths, "blk_hproj_split", name("blk_hproj"));
    let mut out = Vec::with_capacity(slots.len());
    for (j, sl) in slots.iter().enumerate() {
        let p = &sl.pfx;
        let scores =
            gb.add_intermediate(format!("{p}blk_scores"), SynDataType::Float, &[TOPK, TOPK, s]);
        gb.add_node(
            "gaudium_df_score",
            format!("{p}blk_score"),
            &[cands[j], unaries[j], hps[j], pred, succ, sl.ids_blk],
            &[scores],
            &[],
        );
        let drafts = gb.add_persistent_tensor(format!("{p}blk_drafts"), SynDataType::Int32, &[s]);
        let alts = gb.add_intermediate(format!("{p}blk_alts"), SynDataType::Int32, &[s]);
        let alts2 = gb.add_intermediate(format!("{p}blk_alts2"), SynDataType::Int32, &[s]);
        gb.add_node(
            "gaudium_df_walk",
            format!("{p}blk_walk"),
            &[scores, cands[j]],
            &[drafts, alts, alts2],
            &[],
        );
        out.push(BlockOut {
            drafts,
            alts,
            alts2,
        });
    }
    out
}

/// The drafter section of a step recipe, after the accept: context update for the `t` verified
/// rows, the next block anchored on the bonus token at `cursor_out`, and the next step's ids.
#[allow(clippy::too_many_arguments)]
pub fn append_step_drafter(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    taps: &[TensorId],
    t: u64,
    cursor: TensorId,
    depth: TensorId,
    tokens: TensorId,
    a_out: TensorId,
    cursor_out: TensorId,
    lmax: u64,
) {
    let slot = StepSlot {
        pfx: String::new(),
        samp: Default::default(),
        t,
        cursor,
        tokens,
        a_out,
        cursor_out,
    };
    append_step_drafter_slots(gb, spec, dc, taps, &[slot], depth, lmax);
}

/// [`append_step_drafter`] for several slots in one launch: the context pass over every slot's
/// verify rows and the next blocks of every slot side by side, each drafter weight read once
/// (`taps[i]` = tap `i` over every slot's rows, slot by slot). With one slot without a prefix
/// this is the single-stream drafter section.
pub fn append_step_drafter_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    taps: &[TensorId],
    slots: &[StepSlot],
    depth: TensorId,
    lmax: u64,
) {
    let (rc, rs) = rope_tables(gb, lmax);
    let ctx: Vec<CtxSlot> = slots
        .iter()
        .map(|sl| CtxSlot {
            pfx: sl.pfx.clone(),
            t: sl.t,
            cursor: sl.cursor,
            fix: gb.get_or_add_persistent_tensor(
                format!("{}df_nofix", sl.pfx),
                SynDataType::Int32,
                &[2],
            ),
        })
        .collect();
    append_ctx_pass_slots(gb, dc, taps, &ctx, depth, rc, rs, lmax);
    let mut blk = Vec::with_capacity(slots.len());
    for (sl, c) in slots.iter().zip(&ctx) {
        let pfx = &sl.pfx;
        let ids_blk = gb.add_intermediate(
            format!("{pfx}df_ids_blk"),
            SynDataType::Int32,
            &[dc.block],
        );
        gb.add_node(
            "gaudium_df_ids",
            format!("{pfx}df_ids"),
            &[sl.tokens, sl.a_out],
            &[ids_blk],
            &u32_params(&[dc.mask_id as u32]),
        );
        blk.push(BlkSlot {
            pfx: pfx.clone(),
            ids_blk,
            cur_blk: sl.cursor_out,
            fix: c.fix,
        });
    }
    let outs = append_block_pass_slots(gb, spec, dc, &blk, rc, rs, lmax);
    for (sl, out) in slots.iter().zip(outs) {
        let pfx = &sl.pfx;
        // (lookup rows are one stream's: the tail appended after the block makes `next_ids`)
        let next_name = if dc.lookup.rows > 0 {
            super::dspine::LOOKUP_CHAIN
        } else {
            "next_ids"
        };
        let next_ids =
            gb.add_persistent_tensor(format!("{pfx}{next_name}"), SynDataType::Int32, &[dc.block]);
        gb.add_node(
            "gaudium_df_next",
            format!("{pfx}next_ids"),
            &[sl.tokens, sl.a_out, out.drafts, out.alts, out.alts2],
            &[next_ids],
            &u32_params(&[(dc.block - 1) as u32]),
        );
    }
}

/// The speculative step recipe with this drafter: the verify + accept graph of the core, then the
/// drafter section on the step's own tensors (taps = the verify rows' layer outputs).
pub fn build_step_graph(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_step_graph_as(spec, dc, lmax, nch, t, ns, elf_hashes, false)
}

/// [`build_step_graph`], or (`sampled`) the step of a sampled request: the verify rows sample on
/// the card at their own positions (`g_spec_df2s_*`); the drafts stay the drafter's greedy walk.
#[allow(clippy::too_many_arguments)]
pub fn build_step_graph_as(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    let mut gb = super::build_spec_step_graph_as(spec, lmax, nch, t, ns, None, elf_hashes, sampled);
    gb.set_recipe_name(if sampled {
        format!("g_spec_df2s_T{t}_C{nch}")
    } else {
        format!("g_spec_df2_T{t}_C{nch}")
    });
    let i32s = SynDataType::Int32;
    let taps: Vec<TensorId> = dc
        .taps
        .iter()
        .map(|&l| {
            gb.get_or_add_persistent_tensor(
                format!("L{l}_out"),
                SynDataType::Bf16,
                &[spec.hidden, t],
            )
        })
        .collect();
    let cursor = gb.get_or_add_persistent_tensor("cursor", i32s, &[1]);
    let depth = gb.get_or_add_persistent_tensor("sp_depth", i32s, &[t]);
    let tokens = gb.get_or_add_persistent_tensor("tokens", i32s, &[1, t]);
    let a_out = gb.get_or_add_persistent_tensor("a_out", i32s, &[1]);
    let cursor_out = gb.get_or_add_persistent_tensor("cursor_out", i32s, &[1]);
    append_step_drafter(
        &mut gb, spec, dc, &taps, t, cursor, depth, tokens, a_out, cursor_out, lmax,
    );
    if let Some(lt) = dc.lookup.tail(dc.block) {
        let ids = gb.get_or_add_persistent_tensor("ids", i32s, &[t]);
        super::dspine::append_lookup_tail(&mut gb, &lt, ids, cursor, a_out, lmax, false);
    }
    gb
}

/// Drafter context for a prefill tile of `t` rows (`df_tap{i}` = the tile's tap outputs).
pub fn build_ctx_graph(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    t: u64,
    lmax: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    context_inputs(
        format!("g_spec_df2ctx_T{t}"), spec.hidden, dc.taps.len(), t, lmax, elf_hashes,
        |gb, hs, cursor, depth, nofix, rc, rs| {
            append_ctx_pass(gb, dc, hs, t, cursor, depth, nofix, rc, rs, lmax);
        },
    )
}

/// The first draft block after the prefill (anchor = the prefill's token at position `P`).
pub fn build_block0_graph(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let mut gb = GraphBuilder::new("g_spec_df2blk0");
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let ids_blk = gb.add_persistent_tensor("df_ids_pre", SynDataType::Int32, &[dc.block]);
    let cur_blk = gb.add_persistent_tensor("df_cur_pre", SynDataType::Int32, &[1]);
    let nofix = gb.get_or_add_persistent_tensor("df_nofix", SynDataType::Int32, &[2]);
    let (rc, rs) = rope_tables(&mut gb, lmax);
    let _ = append_block_pass(&mut gb, spec, dc, ids_blk, cur_blk, nofix, rc, rs, lmax);
    gb
}

// ============================================================================
// Loaded drafter
// ============================================================================

/// A DFlash2 checkpoint opened for one target model: config, mapped weights, and its own recipes.
pub struct DFlash2 {
    pub cfg: DFlash2Cfg,
    store: Option<SafetensorsStore>,
    ctx_recipes: HashMap<u64, CompiledRecipe>,
    blk0: Option<CompiledRecipe>,
    blk0_launch: Option<PreparedLaunch>,
    pool: BTreeMap<String, u64>,
    /// Rows of the eagerly compiled context recipe (the engine's prefill tile).
    full_tile: u64,
    /// First valid ring position the card holds (`df_nofix[0]`, ring form; -1 = no bound).
    ctx_floor: i32,
    /// [lanes] The pool's lane-owned entries change owner between launches.
    lanes_on: bool,
}

impl DFlash2Cfg {
    /// Host bytes of [`DV_HEAD`]: the draft vocabulary's rows of the BF16 readout matrix `full`
    /// (`[vocab, hidden]`), in the order of [`super::mtp::draft_vocab_ids`].
    pub(crate) fn draft_vocab_rows(
        &self,
        spec: &ModelSpec,
        full: &[u8],
    ) -> Result<Vec<u8>, String> {
        let row = (spec.hidden * 2) as usize;
        if full.len() as u64 != spec.vocab * spec.hidden * 2 {
            return Err(format!(
                "draft vocabulary: the readout matrix has {} bytes, a BF16 [{}, {}] has {}",
                full.len(),
                spec.vocab,
                spec.hidden,
                spec.vocab * spec.hidden * 2
            ));
        }
        let ids = super::mtp::draft_vocab_ids(spec, self.nvd);
        let mut rows = Vec::with_capacity(ids.len() * row);
        for &id in &ids {
            let o = id as usize * row;
            rows.extend_from_slice(&full[o..o + row]);
        }
        Ok(rows)
    }

    /// Host bytes of [`DV_IDS`]: the token id of every row of the draft vocabulary.
    pub(crate) fn draft_vocab_table(&self, spec: &ModelSpec) -> Vec<u8> {
        super::mtp::draft_vocab_ids(spec, self.nvd)
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect()
    }
}

/// The checkpoint of a drafter and its shapes: all its weights are made from. Threads can share it,
/// which they cannot the drafter itself with its recipes.
#[derive(Clone, Copy)]
pub(crate) struct Weights<'a> {
    pub(crate) cfg: &'a DFlash2Cfg,
    store: &'a SafetensorsStore,
}

impl<'a> Weights<'a> {
    /// A BF16 drafter tensor of `shape`: borrowed from the mapping, or produced on read (a
    /// GGUF drafter's tensor).
    fn need(&self, name: &str, shape: &[u64]) -> Result<Cow<'a, [u8]>, String> {
        let store = self.store;
        let meta = store
            .get(name)
            .map_err(|e| format!("drafter tensor '{name}': {e}"))?;
        if meta.dtype != "BF16" || meta.shape != shape {
            return Err(format!(
                "drafter tensor '{name}' is {} {:?}, expected BF16 {shape:?}",
                meta.dtype, meta.shape
            ));
        }
        store
            .tensor_data(name)
            .map_err(|e| format!("drafter tensor '{name}': {e}"))
    }

    /// The FP8 input scales of layer `l` at [`FP8_SITES`].
    fn input_scales(&self, l: usize) -> Result<[f32; 4], String> {
        let (lp, hid) = (format!("layers.{l}."), self.cfg.hidden);
        let conv = |conv: &str| self.need(&format!("{lp}{conv}.base_kernel"), &[2, CONV_TAPS, hid]);
        let [n1, n2, v, gate, up] = ["w_in", "w_post", "W_v", "W_gate", "W_up"].map(|w| self.pack(&format!("D{l}_{w}"), 0));
        let (n1, n2, v, gate, up) = (n1?, n2?, v?, gate?, up?);
        let (c1, c2) = (conv("attention_conv")?, conv("mlp_conv")?);
        // (the side in front of the sublayer comes first)
        let before = (CONV_TAPS * hid * 2) as usize;
        let layer = crate::engine::draft_scales::Layer { attention: (&n1, Some(&c1[..before])), values: Some(&v), mlp: (&n2, Some(&c2[..before])), gate: &gate, up: &up };
        layer.scales().map_err(|e| format!("DFlash2 layer {l}: {e}"))
    }

    /// Device bytes of one drafter weight tensor.
    pub(crate) fn pack(&self, name: &str, lmax: u64) -> Result<Cow<'a, [u8]>, String> {
        let c = self.cfg;
        let (hid, inter, vocab) = (c.hidden, c.intermediate, c.vocab);
        let raw = |n: &str, shape: &[u64]| self.need(n, shape);
        let sel = "candidate_selector.";
        match name {
            "df_W_fc" => return raw("fc.weight", &[hid, hid * c.taps.len() as u64]),
            "df_w_hn" => return raw("hidden_norm.weight", &[hid]),
            "df_w_final" => return raw("norm.weight", &[hid]),
            "df_W_hp" => return raw(&format!("{sel}hidden_projection.weight"), &[RANK, hid]),
            "df_pred" => return raw(&format!("{sel}predecessor_codebook"), &[vocab, RANK]),
            "df_succ" => return raw(&format!("{sel}successor_codebook"), &[vocab, RANK]),
            "df_nofix" => {
                return Ok(Cow::Owned(
                    [-1i32, -1].iter().flat_map(|v| v.to_le_bytes()).collect(),
                ))
            }
            "rope128_c" | "rope128_s" => {
                let (rc, rs) =
                    packer_dflash2::rope128_tables(c.rope_theta, (lmax + ROPE_PAD) as usize);
                let t = if name == "rope128_c" { rc } else { rs };
                return Ok(Cow::Owned(packer_dflash2::f32_bytes(&t)));
            }
            _ => {}
        }
        if let Some((l, site, inverse)) = fp8_input_scale(name) {
            let s = self.input_scales(l)?[site];
            return Ok(Cow::Owned(if inverse { 1.0 / s } else { s }.to_le_bytes().into()));
        }
        let Some((l, what)) = drafter_layer_suffix(name) else {
            return Err(format!("dflash2: no packing rule for '{name}'"));
        };
        if let Some((of, scales)) = fp8_matrix_of(what) {
            let w = self.pack(&format!("D{l}_{of}"), lmax)?;
            let k = match of {
                "W_o" => c.q_dim(),
                "W_down" => inter,
                _ => hid,
            } as usize;
            return Ok(Cow::Owned(if scales {
                crate::fp8::row_scales_bf16(&w, k).iter().flat_map(|s| s.to_le_bytes()).collect()
            } else {
                let w: Vec<u16> = w.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect();
                crate::fp8::quantize_rows_bf16(&w, w.len() / k, k, 4).map_err(|e| format!("drafter matrix {name}: {e}"))?.0
            }));
        }
        let lp = format!("layers.{l}.");
        let lane = |n: &str| {
            self.need(n, &[D_DH])
                .map(|b| Cow::Owned(packer_dflash2::lane_f32(&b)))
        };
        let base = |conv: &str, side: usize| {
            self.need(&format!("{lp}{conv}.base_kernel"), &[2, CONV_TAPS, hid])
                .map(|b| Cow::Owned(packer_dflash2::conv_base(&b, side, hid as usize)))
        };
        let qd = c.q_dim();
        let kvd = c.kv_dim();
        match what {
            "w_in" => raw(&format!("{lp}input_layernorm.weight"), &[hid]),
            "w_post" => raw(&format!("{lp}post_attention_layernorm.weight"), &[hid]),
            "W_q" => raw(&format!("{lp}self_attn.q_proj.weight"), &[qd, hid]),
            "W_k" => raw(&format!("{lp}self_attn.k_proj.weight"), &[kvd, hid]),
            "W_v" => raw(&format!("{lp}self_attn.v_proj.weight"), &[kvd, hid]),
            "W_o" => raw(&format!("{lp}self_attn.o_proj.weight"), &[hid, qd]),
            "W_gate" => raw(&format!("{lp}mlp.gate_proj.weight"), &[inter, hid]),
            "W_up" => raw(&format!("{lp}mlp.up_proj.weight"), &[inter, hid]),
            "W_down" => raw(&format!("{lp}mlp.down_proj.weight"), &[hid, inter]),
            "W_ac" => raw(
                &format!("{lp}attention_conv.kernel_projection.weight"),
                &[c.kp, hid],
            ),
            "W_mc" => raw(
                &format!("{lp}mlp_conv.kernel_projection.weight"),
                &[c.kp, hid],
            ),
            "qn_w" => lane(&format!("{lp}self_attn.q_norm.weight")),
            "kn_w" => lane(&format!("{lp}self_attn.k_norm.weight")),
            "ac_base0" => base("attention_conv", 0),
            "ac_base1" => base("attention_conv", 1),
            "mc_base0" => base("mlp_conv", 0),
            "mc_base1" => base("mlp_conv", 1),
            _ => Err(format!("dflash2: no packing rule for '{name}'")),
        }
    }
}

impl DFlash2 {
    /// The drafter at `dir`: a checkpoint directory, or a GGUF file of the drafter (or a
    /// directory of one), read as its checkpoint (`gguf::dflash2`).
    pub fn open(dir: &Path, spec: &ModelSpec) -> Result<Self, String> {
        let (text, store) = if crate::gguf::dflash2::is_dflash_gguf(dir) {
            crate::gguf::dflash2::open(dir)
                .map_err(|e| format!("open drafter GGUF {}: {e}", dir.display()))?
        } else {
            let text = std::fs::read_to_string(dir.join("config.json"))
                .map_err(|e| format!("read {}/config.json: {e}", dir.display()))?;
            let store = SafetensorsStore::open(dir)
                .map_err(|e| format!("open drafter safetensors in {}: {e}", dir.display()))?;
            (text, store)
        };
        let cfg = DFlash2Cfg::from_json(&text)?;
        cfg.check_target(spec)?;
        Ok(Self {
            cfg,
            store: Some(store),
            ctx_recipes: HashMap::new(),
            blk0: None,
            blk0_launch: None,
            pool: BTreeMap::new(),
            full_tile: 0,
            ctx_floor: -1,
            lanes_on: false,
        })
    }

    fn store(&self) -> Result<&SafetensorsStore, String> {
        self.store
            .as_ref()
            .ok_or_else(|| "dflash2: weight store already closed".to_string())
    }

    /// Releases the mapped checkpoint files once all weights have been uploaded to the device.
    fn close_store(&mut self) {
        self.store = None;
    }

    /// What the weights are made from.
    pub(crate) fn weights(&self) -> Result<Weights<'_>, String> {
        Ok(Weights { cfg: &self.cfg, store: self.store()? })
    }

    /// Device bytes of one drafter weight tensor.
    pub(crate) fn pack(&self, name: &str, lmax: u64) -> Result<Cow<'_, [u8]>, String> {
        self.weights()?.pack(name, lmax)
    }

    /// Compiles the recipes whose workspace must be known before the allocation seal.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_eager(
        &mut self,
        spec: &ModelSpec,
        lmax: u64,
        prefill_tile: u64,
        elf_hashes: &[(String, String)],
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        verbose: bool,
    ) -> Result<u64, String> {
        let blk0 = build_block0_graph(spec, &self.cfg, lmax, elf_hashes)
            .compile(Arc::clone(api), cache, driver_version)
            .map_err(|e| format!("compile dflash2 block0: {e}"))?;
        let ctx = build_ctx_graph(spec, &self.cfg, prefill_tile, lmax, elf_hashes)
            .compile(Arc::clone(api), cache, driver_version)
            .map_err(|e| format!("compile dflash2 ctx T={prefill_tile}: {e}"))?;
        if verbose {
            for r in [&blk0, &ctx] {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB",
                    r.name,
                    r.from_cache,
                    r.ws_size as f64 / (1024.0 * 1024.0)
                );
            }
        }
        let ws = blk0.ws_size.max(ctx.ws_size);
        self.blk0 = Some(blk0);
        self.ctx_recipes.insert(prefill_tile, ctx);
        self.full_tile = prefill_tile;
        Ok(ws)
    }

    /// After the seal: uploads the draft vocabulary of the block readout (the `lm_head` rows of
    /// [`super::mtp::draft_vocab_ids`] and the row -> token id table), when one is set.
    pub fn upload_draft_vocab(
        &self,
        dev: &HpuDevice,
        spec: &ModelSpec,
        packer: &WeightPacker<'_>,
        stage: &mut PinnedBuf,
        addr: &BTreeMap<String, u64>,
    ) -> Result<(), String> {
        if self.cfg.nvd == 0 {
            return Ok(());
        }
        let full = packer.pack_weight(if spec.tie_word_embeddings {
            "embed_table"
        } else {
            "W_lm"
        })?;
        self.upload_draft_vocab_from(dev, spec, &full, stage, addr)
    }

    /// [`Self::upload_draft_vocab`] from pre-packed BF16 `lm_head` bytes (`[vocab, hidden]`).
    pub fn upload_draft_vocab_from(
        &self,
        dev: &HpuDevice,
        spec: &ModelSpec,
        full: &[u8],
        stage: &mut PinnedBuf,
        addr: &BTreeMap<String, u64>,
    ) -> Result<(), String> {
        if self.cfg.nvd == 0 {
            return Ok(());
        }
        let rows = self.cfg.draft_vocab_rows(spec, full)?;
        dev.upload_h2d_chunked(&rows, addr[DV_HEAD], stage)
            .map_err(|e| format!("upload {DV_HEAD}: {e}"))?;
        dev.upload_h2d_chunked(&self.cfg.draft_vocab_table(spec), addr[DV_IDS], stage)
            .map_err(|e| format!("upload {DV_IDS}: {e}"))
    }

    /// After the seal: uploads the drafter weights and prepares its launches.
    /// `pool` = every address a drafter recipe may bind (target weights + this module's buffers).
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &mut self,
        dev: &HpuDevice,
        spec: &ModelSpec,
        stage: &mut PinnedBuf,
        weight_specs: &BTreeMap<String, u64>,
        addr: &BTreeMap<String, u64>,
        pool: &BTreeMap<String, u64>,
        lmax: u64,
        verbose: bool,
    ) -> Result<(), String> {
        let t0 = Instant::now();
        let mut uploaded = 0u64;
        for (name, &bytes) in weight_specs {
            if !is_drafter_weight(name) {
                continue;
            }
            let data = self.pack(name, lmax)?;
            if data.len() as u64 != bytes {
                return Err(format!(
                    "drafter weight '{name}' packed size {} != graph tensor size {bytes}",
                    data.len()
                ));
            }
            dev.upload_h2d_chunked(&data, addr[name], stage)
                .map_err(|e| format!("upload drafter weight '{name}': {e}"))?;
            uploaded += bytes;
        }
        self.close_store();
        if verbose {
            eprintln!(
                "[gaudium] dflash2: uploaded {:.2} GiB drafter weights + tables in {:.2}s",
                uploaded as f64 / (1u64 << 30) as f64,
                t0.elapsed().as_secs_f64()
            );
        }
        self.pool = pool.clone();
        // The tap buffers start as zeros: a full-tile context pass over a short tile must only
        // ever read finite rows (see `launch_ctx`).
        let tap_bytes = (spec.hidden * self.full_tile * 2) as usize;
        let zeros = vec![0u8; tap_bytes];
        for i in 0..self.cfg.taps.len() {
            dev.upload_h2d_chunked(&zeros, addr[&format!("df_tap{i}")], stage)
                .map_err(|e| format!("zero drafter tap {i}: {e}"))?;
        }
        let mut blk0 = self.blk0.take().expect("block0 compiled before the seal");
        blk0.bind_shared_workspace(dev)
            .map_err(|e| format!("bind dflash2 block0 ws: {e}"))?;
        let exact = select_exact_bindings(&blk0, &self.pool)?;
        self.blk0_launch = Some(
            blk0.prepare_launch(&exact)
                .map_err(|e| format!("prepare dflash2 block0: {e}"))?,
        );
        self.blk0 = Some(blk0);
        for r in self.ctx_recipes.values_mut() {
            r.bind_shared_workspace(dev)
                .map_err(|e| format!("bind dflash2 ctx ws: {e}"))?;
        }
        Ok(())
    }

    /// Prefill routing of the target-layer taps: a tapped layer writes its output to the tap
    /// buffer and the next layer reads it from there.
    pub fn prefill_io(
        &self,
        addr: &BTreeMap<String, u64>,
        l: usize,
        xin: u64,
        xout: u64,
    ) -> (u64, u64) {
        let tap = |layer: usize| {
            self.cfg
                .taps
                .iter()
                .position(|&t| t == layer)
                .map(|i| addr[&format!("df_tap{i}")])
        };
        let xin = if l > 0 {
            tap(l - 1).unwrap_or(xin)
        } else {
            xin
        };
        (xin, tap(l).unwrap_or(xout))
    }

    /// Launches the context pass for the prefill tile of `tile_len` rows at position `pos` (taps
    /// already in place).
    ///
    /// A short last tile runs through the full-tile recipe when its rows fit below the context
    /// end: the rows past `tile_len` are older tap rows, kept finite (`zero_padded_taps`), and the slots they write
    /// lie at positions the prompt has not reached, which the block attention masks and the decode
    /// steps overwrite before they become visible (a ring holds a whole pass beside its window,
    /// so those slots are never inside one). That keeps one context recipe per engine instead of
    /// one per prompt length.
    ///
    /// `over` (tensor name -> address) replaces the pass's own buffers: the tap rows and cursor
    /// of a tile that the two-tile prefill loop keeps on its second buffer set.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_ctx(
        &mut self,
        dev: &HpuDevice,
        spec: &ModelSpec,
        cache: &RecipeCache,
        driver_version: &str,
        elf_hashes: &[(String, String)],
        lmax: u64,
        pos: u64,
        tile_len: u64,
        over: Option<&BTreeMap<String, u64>>,
    ) -> Result<(), String> {
        let tile_len = if pos + self.full_tile <= lmax {
            self.full_tile
        } else {
            tile_len
        };
        super::draft_context::launch(
            "dflash2", dev, cache, driver_version, &mut self.ctx_recipes, &self.pool,
            over, tile_len, |t| build_ctx_graph(spec, &self.cfg, t, lmax, elf_hashes),
        )
    }

    /// Sets the first position whose context ring row is valid for the request that follows
    /// (`gaudium_df_softr` reads it as `lim[0]`; a position below it is never attended). Only the
    /// ring form has this bound: the linear kernels read the same tensor as a tree fix-up pair
    /// that must stay `(-1, -1)`. The value is uploaded when it changes.
    pub fn set_context_floor(
        &mut self,
        dev: &HpuDevice,
        stage_io: &mut PinnedBuf,
        floor: u64,
    ) -> Result<(), String> {
        if self.cfg.ring == 0 {
            return Ok(());
        }
        super::draft_context::set_floor(
            "dflash2", dev, stage_io, &self.pool, &mut self.ctx_floor, floor,
        )
    }

    /// [lanes] Names of the pool entries a lane owns: its context caches and context bound.
    pub fn lane_pool_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .pool
            .keys()
            .filter(|n| is_drafter_kv(n))
            .cloned()
            .collect();
        v.push("df_nofix".to_string());
        v
    }

    /// Address of a named pool tensor (`df_nofix`, `D*_kcache`, etc.) for the currently active lane.
    pub fn pool_addr(&self, name: &str) -> Option<u64> {
        self.pool.get(name).copied()
    }

    /// [lanes] Exchanges the lane-owned pool entries and the cached context bound with `lane`
    /// (the active lane's values go into `lane`, `lane`'s become the drafter's).
    pub fn swap_lane(&mut self, lane: &mut super::dspine::DSpineLane) {
        self.lanes_on = true;
        lane.exchange(&mut self.pool, &mut self.ctx_floor);
    }

    /// [lanes] Saves the currently active lane's owned pool entries and cached context bound into
    /// `cur`, and activates `next`'s owned entries on this drafter (leaving `next` empty as the
    /// active-lane placeholder). Unlike `swap_lane`, works when the active lane's saved map starts
    /// empty.
    pub fn switch_lane(
        &mut self,
        cur: &mut super::dspine::DSpineLane,
        next: &mut super::dspine::DSpineLane,
    ) {
        self.lanes_on = true;
        cur.pool.clear();
        for (name, next_addr) in std::mem::take(&mut next.pool) {
            if let Some(slot) = self.pool.get_mut(&name) {
                let prev = std::mem::replace(slot, next_addr);
                cur.pool.insert(name, prev);
            }
        }
        cur.ctx_floor = std::mem::replace(&mut self.ctx_floor, next.ctx_floor);
        next.ctx_floor = -1;
    }

    /// A drafter over tensors held in memory, for host tests of its packing.
    #[cfg(test)]
    pub(crate) fn for_test_store(cfg: DFlash2Cfg, store: SafetensorsStore) -> Self {
        Self {
            store: Some(store),
            ..Self::for_test_pool(cfg, BTreeMap::new(), -1)
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test_pool(
        cfg: DFlash2Cfg,
        pool: BTreeMap<String, u64>,
        ctx_floor: i32,
    ) -> Self {
        Self {
            cfg,
            store: None,
            ctx_recipes: HashMap::new(),
            blk0: None,
            blk0_launch: None,
            pool,
            full_tile: 0,
            ctx_floor,
            lanes_on: false,
        }
    }

    /// Drafts the first block: anchor `t0` at position `cur`. Returns `block - 1` drafts.
    pub fn launch_block0(
        &mut self,
        dev: &HpuDevice,
        stage_io: &mut PinnedBuf,
        t0: i32,
        cur: i32,
    ) -> Result<Vec<i32>, String> {
        let blk = self.cfg.block as usize;
        let buf = stage_io.as_mut_slice();
        for j in 0..blk {
            let v = if j == 0 { t0 } else { self.cfg.mask_id };
            buf[j * 4..j * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let cur_off = (blk * 4).next_multiple_of(64);
        buf[cur_off..cur_off + 4].copy_from_slice(&cur.to_le_bytes());
        dev.copy_h2d_pinned_batch_sync(
            stage_io,
            &[
                (0, blk * 4, self.pool["df_ids_pre"]),
                (cur_off, 4, self.pool["df_cur_pre"]),
            ],
        )
        .map_err(|e| format!("dflash2 block0 H2D: {e}"))?;
        let r = self.blk0.as_ref().expect("block0 recipe");
        if self.lanes_on {
            // the active lane's context caches (its addresses are the pool's current ones)
            let exact = select_exact_bindings(r, &self.pool)?;
            r.launch_checked(dev, &exact)
        } else {
            r.launch_prepared(dev, self.blk0_launch.as_ref().expect("block0 launch"))
        }
        .map_err(|e| format!("launch dflash2 block0: {e}"))?;
        unsafe { dev.sync_stream(dev.compute_stream()) }
            .map_err(|e| format!("sync dflash2 block0: {e}"))?;
        let n = blk - 1;
        dev.copy_d2h_pinned_sync(self.pool["blk_drafts"], stage_io, n * 4)
            .map_err(|e| format!("dflash2 block0 D2H: {e}"))?;
        Ok(stage_io.as_slice()[..n * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect())
    }

    /// Abandons compiled drafter recipe handles when device teardown could not drain streams.
    pub fn leak_recipes_for_device_teardown(&mut self) {
        for recipe in self.ctx_recipes.values_mut() {
            recipe.leak_for_device_teardown();
        }
        if let Some(blk0) = self.blk0.as_mut() {
            blk0.leak_for_device_teardown();
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn the_block_kernel_runs_only_rows_past_one_block() {
        assert_eq!(conv_blocks(8, 8), None);
        assert_eq!(conv_blocks(1, 8), None);
        assert_eq!(conv_blocks(16, 8), Some(8));
        assert_eq!(conv_blocks(9, 8), Some(8));
        // a block of 0 rows never reaches the kernel as 0
        assert_eq!(conv_blocks(4, 0), Some(1));
        assert_eq!(conv_blocks(u64::MAX, u64::MAX - 1), Some(u32::MAX));
    }

    pub const CFG_27B: &str = r#"{
      "architectures": ["DFlash2DraftModel"], "is_causal": false,
      "dflash_config": {
        "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 248070,
        "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [5, 19, 33, 47, 61]
      },
      "head_dim": 128, "hidden_size": 5120, "intermediate_size": 17408,
      "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                      "sliding_attention", "sliding_attention"],
      "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
      "num_target_layers": 64, "rms_norm_eps": 1e-06,
      "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
      "sliding_window": 2048, "tie_word_embeddings": false, "use_sliding_window": true,
      "vocab_size": 248320
    }"#;

    fn target_27b() -> ModelSpec {
        ModelSpec::from_config_json(
            r#"{"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
              "text_config": {"model_type": "qwen3_5_text", "hidden_size": 5120,
                "intermediate_size": 17408, "num_hidden_layers": 64, "num_attention_heads": 24,
                "num_key_value_heads": 4, "head_dim": 256, "vocab_size": 248320,
                "rms_norm_eps": 1e-6, "full_attention_interval": 4, "linear_num_key_heads": 16,
                "linear_num_value_heads": 48, "linear_key_head_dim": 128,
                "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}}}"#,
        )
        .unwrap()
    }

    #[test]
    fn config_contract_is_read_and_checked() {
        let c = DFlash2Cfg::from_json(CFG_27B).unwrap();
        assert_eq!(c.block, 8);
        assert_eq!(c.nl, 5);
        assert_eq!(c.kp, 1280);
        assert_eq!(c.mask_id, 248070);
        assert_eq!(c.window, 2048);
        assert_eq!(c.taps, vec![5, 19, 33, 47, 61]);
        c.check_target(&target_27b()).unwrap();

        // a checkpoint that turns the window off attends to the whole context
        let full = CFG_27B.replace(
            "\"use_sliding_window\": true",
            "\"use_sliding_window\": false",
        );
        assert!(DFlash2Cfg::from_json(&full).unwrap().window > 1 << 20);
        // anything the device graph does not implement fails loudly
        for (from, to) in [
            ("\"block_size\": 8", "\"block_size\": 16"),
            ("\"conv_group_size\": 16", "\"conv_group_size\": 8"),
            ("\"conv_kernel_size\": 2", "\"conv_kernel_size\": 3"),
            ("\"selector_rank\": 256", "\"selector_rank\": 128"),
            ("\"selector_top_k\": 16", "\"selector_top_k\": 8"),
            ("\"head_dim\": 128", "\"head_dim\": 256"),
            ("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 0"),
            (
                "\"sliding_attention\", \"sliding_attention\",\n",
                "\"full_attention\", \"sliding_attention\",\n",
            ),
        ] {
            assert!(CFG_27B.contains(from), "{from}");
            assert!(
                DFlash2Cfg::from_json(&CFG_27B.replace(from, to)).is_err(),
                "{from}"
            );
        }
        // causal 16Q/2KV DFlash2 (Qwen4-35B-A3B-Dflash2) parses cleanly and selects g2q8 + causal kernels
        let q4_df = CFG_27B
            .replace("\"is_causal\": false", "\"is_causal\": true")
            .replace("\"hidden_size\": 5120", "\"hidden_size\": 2048")
            .replace("\"intermediate_size\": 17408", "\"intermediate_size\": 6144")
            .replace("\"num_attention_heads\": 32", "\"num_attention_heads\": 16")
            .replace("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 2")
            .replace("[5, 19, 33, 47, 61]", "[19, 23, 27, 31, 35]");
        let c4 = DFlash2Cfg::from_json(&q4_df).unwrap();
        assert_eq!((c4.n_heads, c4.n_kv_heads, c4.gq(), c4.is_causal), (16, 2, 8, true));
        assert_eq!(c4.q_dim(), 2048);
        assert_eq!(c4.kv_dim(), 256);
        assert!(c4.extra_elfs().contains(&"GAUDIUM_DFAPREP_G2Q8_ELF"));
        assert!(c4.extra_elfs().contains(&"GAUDIUM_DFPOST_G2Q8_ELF"));
        assert!(c4.extra_elfs().contains(&"GAUDIUM_DSSOFT_ELF"));
        // a block drafter without convolutions and selector is another drafter
        let plain = CFG_27B
            .replace("\"conv_group_size\": 16, ", "")
            .replace("\"selector_rank\": 256, ", "");
        assert!(DFlash2Cfg::from_json(&plain).is_err());
        // a drafter for another target is refused
        let other = CFG_27B.replace("\"hidden_size\": 5120", "\"hidden_size\": 4096");
        assert!(DFlash2Cfg::from_json(&other)
            .unwrap()
            .check_target(&target_27b())
            .is_err());
    }

    #[test]
    fn tensor_names_are_classified_for_the_device_plan() {
        assert!(is_drafter_kv("D0_kcache") && is_drafter_kv("D4_vcache"));
        assert!(!is_drafter_kv("L3_kcache") && !is_drafter_kv("D0_qb"));
        for w in [
            "df_W_fc",
            "df_w_final",
            "df_W_hp",
            "df_pred",
            "df_succ",
            "D2_W_gate",
            "D0_W_ac",
            "D4_W_mc",
            "D1_ac_base0",
            "D3_mc_base1",
            "D0_qn_w",
            "rope128_s",
        ] {
            assert!(is_drafter_weight(w), "{w}");
        }
        for a in [
            "D0_q",
            "D0_sc",
            "D0_acoef",
            "D0_acoef_bf",
            "D0_hc",
            "blk_drafts",
            "blk_hf",
            "ctx_cat",
            "L0_W_o",
            "D0_kcache",
        ] {
            assert!(!is_drafter_weight(a), "{a}");
        }
    }

    #[test]
    fn step_graph_appends_the_drafter_to_the_verify_core() {
        let spec = target_27b();
        let dc = DFlash2Cfg::from_json(CFG_27B).unwrap();
        let gb = build_step_graph(&spec, &dc, 4096, 1, 6, 8, &[]);
        let specs = gb.persistent_tensor_specs();
        let count = |n: &str| specs.iter().filter(|t| t.0 == n).count();
        // the drafter binds the verify core's own tensors (no second tensor of the same name)
        for n in [
            "L5_out",
            "L61_out",
            "cursor",
            "cursor_out",
            "tokens",
            "a_out",
            "sp_depth",
            "embed_table",
            "W_lm",
            "D0_kcache",
            "D4_vcache",
            "D0_W_k",
        ] {
            assert_eq!(count(n), 1, "{n}");
        }
        let all = gb.all_tensor_specs();
        let all_dims = |n: &str| all.iter().find(|t| t.0 == n).map(|t| t.2.clone());
        let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
        // a 6-row verify still drafts the whole block; single-launch drafter activations stay
        // compiler-placed intermediates rather than persistent tensors
        assert_eq!(dims("next_ids"), Some(vec![8]));
        assert_eq!(dims("D0_ac_base1"), Some(vec![5120, 2]));
        assert_eq!(all_dims("ctx_cat"), Some(vec![5 * 5120, 6]));
        assert_eq!(all_dims("D0_acoef"), Some(vec![1280, 8]));
        assert_eq!(all_dims("blk_scores"), Some(vec![16, 16, 7]));
        assert_eq!(all_dims("D0_Pc"), Some(vec![4096, 32, 8]));
        for interm in ["ctx_cat", "D0_acoef", "blk_scores", "blk_logits", "D0_Pc"] {
            assert_eq!(dims(interm), None, "{interm} should be an intermediate");
        }
        assert_eq!(dims("df_pred"), Some(vec![256, 248320]));
        assert_eq!(dims("rope128_c"), Some(vec![128, 4096 + ROPE_PAD]));
        // a recipe of its own, distinct from the verify-only step of the same shape
        let vf = super::super::build_spec_step_graph(&spec, 4096, 1, 6, 8, None, &[]);
        assert_ne!(gb.fingerprint("x"), vf.fingerprint("x"));
        assert_eq!(
            gb.fingerprint("x"),
            build_step_graph(&spec, &dc, 4096, 1, 6, 8, &[]).fingerprint("x")
        );
    }

    #[test]
    fn a_ring_bounds_the_context_attention_by_the_window() {
        let spec = target_27b();
        let linear = DFlash2Cfg::from_json(CFG_27B).unwrap();
        let mut dc = linear.clone();
        // a ring holds the window, a prefill tile and the guard, in 128-row blocks, whatever the
        // context; without its kernels, or in a context it does not shorten, the caches stay linear
        for lmax in [8192u64, 262_144] {
            dc.plan_context(lmax, 512, true);
            assert!(dc.ring >= 2048 + 512 + super::super::dspine::RING_GUARD);
            assert!(dc.ring.is_multiple_of(128));
            assert_eq!(dc.ctx_rows(lmax), dc.ring);
        }
        let ring = dc.ring;
        dc.plan_context(262_144, 512, false);
        assert_eq!((dc.ring, dc.ctx_rows(262_144)), (0, 262_144));
        dc.plan_context(ring, 512, true);
        assert_eq!(dc.ring, 0);
        // a full-attention checkpoint has no window to keep
        let mut full = linear.clone();
        full.window = NO_WINDOW;
        full.plan_context(262_144, 512, true);
        assert_eq!(full.ring, 0);

        dc.plan_context(262_144, 512, true);
        let gb = build_step_graph(&spec, &dc, 262_144, 64, 8, 8, &[]);
        let specs = gb.persistent_tensor_specs();
        let all = gb.all_tensor_specs();
        let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
        let all_dims = |n: &str| all.iter().find(|t| t.0 == n).map(|t| t.2.clone());
        assert_eq!(dims("D0_kcache"), Some(vec![128, ring, 8]));
        assert_eq!(all_dims("D4_sc"), Some(vec![ring, 32, 8]));
        assert_eq!(all_dims("D4_Pc"), Some(vec![ring, 32, 8]));
        assert_eq!(dims("D4_sc"), None);
        assert_eq!(dims("D4_Pc"), None);
        // the rotary tables still reach every position of the context
        assert_eq!(dims("rope128_c"), Some(vec![128, 262_144 + ROPE_PAD]));
        assert_ne!(
            gb.fingerprint("x"),
            build_step_graph(&spec, &linear, 262_144, 64, 8, 8, &[]).fingerprint("x")
        );
        // the words of a context bound: a cold request keeps the load-time value
        assert_eq!(super::super::dspine::floor_word(0), Ok(-1));
        assert_eq!(super::super::dspine::floor_word(4096), Ok(4096));
        assert!(super::super::dspine::floor_word(1 << 40).is_err());
    }

    #[test]
    fn every_weight_of_the_graphs_has_a_packing_rule_name() {
        let spec = target_27b();
        let dc = DFlash2Cfg::from_json(CFG_27B).unwrap();
        let mut names = std::collections::BTreeSet::new();
        for gb in [
            build_step_graph(&spec, &dc, 4096, 1, 8, 8, &[]),
            build_ctx_graph(&spec, &dc, 128, 4096, &[]),
            build_block0_graph(&spec, &dc, 4096, &[]),
        ] {
            for (name, ..) in gb.persistent_tensor_specs() {
                if is_drafter_weight(&name) {
                    names.insert(name);
                }
            }
        }
        // 9 global tensors + 17 per layer
        assert_eq!(names.len(), 9 + 17 * 5);
    }

    /// The FP8 form changes the seven large products of a layer, and what they need is made from the
    /// BF16 checkpoint: codes and scales give the matrix back, a site's scale times its inverse is 1.
    #[test]
    fn fp8_layers_are_made_from_the_bf16_checkpoint() {
        let spec = target_27b();
        let bf16 = DFlash2Cfg::from_json(CFG_27B).unwrap();
        let fp8 = DFlash2Cfg { fp8: true, ..bf16.clone() };
        let [a, b] = [&bf16, &fp8].map(|dc| build_step_graph(&spec, dc, 4096, 1, 8, 8, &[]));
        let count = |g: &GraphBuilder, guid: &str| g.node_io_views().iter().filter(|n| n.guid == guid && !n.name.starts_with('L')).count();
        assert_eq!((count(&a, "fp8_gemm_bf16"), count(&a, "convert_to_fp8_bf16")), (0, 0));
        assert_eq!((count(&b, "fp8_gemm_bf16"), count(&b, "convert_to_fp8_bf16")), (7 * 5, 4 * 5));
        assert_eq!(count(&a, "gemm") - count(&b, "gemm"), 7 * 5);

        struct Held(Vec<u8>);
        impl crate::safetensors::LazyRows for Held {
            fn rows_bf16(&self, _: u64, _: u64, _: &mut [u16]) {
                unreachable!("the tensor is held in memory")
            }
            fn mapped_bytes(&self) -> Option<&[u8]> {
                Some(&self.0)
            }
        }
        // (small layers of the same form)
        let dc = DFlash2Cfg { hidden: 256, intermediate: 512, n_heads: 4, n_kv_heads: 2, ..fp8 };
        let (h, i, qd, kvd) = (dc.hidden, dc.intermediate, dc.q_dim(), dc.kv_dim());
        let mut store = SafetensorsStore::empty();
        for (name, shape) in [
            ("input_layernorm.weight", vec![h]), ("post_attention_layernorm.weight", vec![h]),
            ("attention_conv.base_kernel", vec![2, 2, h]), ("mlp_conv.base_kernel", vec![2, 2, h]),
            ("self_attn.q_proj.weight", vec![qd, h]), ("self_attn.k_proj.weight", vec![kvd, h]), ("self_attn.v_proj.weight", vec![kvd, h]),
            ("self_attn.o_proj.weight", vec![h, qd]), ("mlp.gate_proj.weight", vec![i, h]), ("mlp.up_proj.weight", vec![i, h]), ("mlp.down_proj.weight", vec![h, i]),
        ] {
            let n = shape.iter().product::<u64>();
            // powers of two, which FP8 holds as they are
            let data = (0..n).flat_map(|x| crate::fp8::f32_to_bf16_rne([1.0, -0.5, 0.25, -0.125, 0.5][(x * 7 % 5) as usize]).to_le_bytes()).collect();
            store.add_lazy(format!("layers.0.{name}"), "BF16".into(), shape, std::sync::Arc::new(Held(data)));
        }
        let d = DFlash2::for_test_store(dc, store);
        let f32s = |b: &[u8]| b.as_chunks::<4>().0.iter().map(|&x| f32::from_le_bytes(x)).collect::<Vec<_>>();
        for site in FP8_SITES {
            let [cs, sa] = ["cs", "sa"].map(|way| f32s(&d.pack(&format!("ds_D0_{site}_{way}"), 4096).unwrap()));
            assert!(cs.len() == 1 && cs[0] * sa[0] == 1.0 && cs[0].log2().fract() == 0.0, "{site}: {cs:?} {sa:?}");
        }
        for (w, k) in [("W_q", h), ("W_k", h), ("W_v", h), ("W_o", qd), ("W_gate", h), ("W_up", h), ("W_down", i)] {
            let [bf16, codes, scales] = ["", "_f8", "_f8s"].map(|form| d.pack(&format!("D0_{w}{form}"), 4096).unwrap());
            let scales = f32s(&scales);
            assert_eq!((codes.len() * 2, scales.len() as u64), (bf16.len(), codes.len() as u64 / k), "{w}");
            for (at, (code, x)) in codes.iter().zip(bf16.as_chunks::<2>().0).enumerate() {
                let x = crate::fp8::bf16_to_f32(u16::from_le_bytes(*x));
                assert_eq!(crate::fp8::e4m3_to_f32(*code) * scales[at / k as usize], x, "{w} {at}");
            }
        }
        for stranger in ["ds_D0_xin_cs", "ds_D0_hc", "D0_W_ac_f8", "ds_D9_hc_cs"] {
            assert!(d.pack(stranger, 4096).is_err(), "{stranger}");
        }
    }

    #[test]
    fn lookup_rows_follow_the_block() {
        let spec = target_27b();
        let mut dc = DFlash2Cfg::from_json(CFG_27B).unwrap();
        let step = |dc: &DFlash2Cfg, t: u64, s: bool| build_step_graph_as(&spec, dc, 4096, 1, t, 16, &[], s);
        let plain = step(&dc, 8, false);
        dc.lookup = super::super::lookup::LookupOpts { rows: 8, cap: 16 };
        assert_eq!(dc.step_ids(), dc.block + 8);
        // (a one-row step runs the drafter and the tail as well: `ds_chain_left`)
        for (t, s) in [(1, false), (8, false), (16, false), (16, true)] {
            let gb = step(&dc, t, s);
            let specs = gb.persistent_tensor_specs();

            let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
            assert_eq!(dims(super::super::dspine::LOOKUP_CHAIN), Some(vec![dc.block]));
            assert_eq!(dims("next_ids"), Some(vec![dc.block + 8]));
            assert_eq!(dims(super::super::dspine::LOOKUP_HIST_OUT), Some(vec![4096]));
            let tail = gb
                .node_io_views()
                .iter()
                .filter(|n| n.guid == "gaudium_pld_tailx")
                .count();
            assert_eq!(tail, 1);
            assert!(!gb.node_io_views().iter().any(|n| n.guid == "gaudium_pld_tail"));
        }
        dc.lookup = Default::default();
        assert_eq!(step(&dc, 8, false).fingerprint("x"), plain.fingerprint("x"));
    }
}
