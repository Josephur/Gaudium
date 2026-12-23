//! Training-free layer-skip self-drafting for `Qwen3Engine` (issue #293).
//!
//! Constructs a reduced-layer draft pass directly from the target model's resident weights (`W_*`)
//! and KV caches with zero additional weight HBM and zero additional KV cache HBM:
//! - Each layer `l` has a [`LayerSkipMode`] (`LsSkip`, `LsAttnOnly`, `LsMlpOnly`, `LsFull`)
//!   validated against the verified Bend core (`verified::ls_plan_ok`).
//! - **Draft step 0 (`g_ls_d0[s]_{sig}_C{nch}`)** selects the bonus token `tokens[a_out]` via
//!   `gaudium_sel`, advances `cursor_out -> cursor_out + 1`, runs only the active layers at
//!   position `cursor_out`, and predicts `draft_1` (greedy argmax or coupled position-seeded
//!   on-card sampler at `cursor_out + 1`). Active GDN layers read from the verified checkpoint
//!   ring at slot `a_out` and write into slot 0 of the dead ring (`verified::ls_gdn_in_buf` /
//!   `verified::ls_gdn_out_buf`).
//! - **Draft steps `d = 1..K-1` (`g_ls_ds[s]_{sig}_C{nch}`)** run the same reduced-layer graph at
//!   `cursor_out + d`, ping-ponging active GDN state between the dead ring (slot 0) and a
//!   dedicated 1-slot per-active-GDN-layer scratch buffer (`ls_L{l}_S`, `ls_L{l}_cs`) so the
//!   verified checkpoint ring is never modified and no launch ever aliases its input/output GDN
//!   buffers (`ls_gdn_never_clobbers_verified`, `ls_gdn_no_alias`, `ls_gdn_step_chains`).
//! - **Pack (`g_ls_pack_K{kd}`)** concatenates `[bonus, draft_1, ..., draft_{kd}]` into
//!   `sp_ids[vp]` on the device (`op_concat`), or `g_ls_pick0` copies `[bonus]` when `kd == 0`.
//! - **Exactness (`AGENTS.md` §7):** Active full-attention layers write draft K/V strictly at
//!   positions `cursor_out .. cursor_out + kd - 1` (never touching verified KV `[0..cursor_out)`),
//!   and the next full-model verify step (`g_spec_vf*_T{kd+1}_C{nch}`) overwrites those positions
//!   with exact full-model K/V across every layer and verifies from the untouched GDN checkpoint
//!   ring. Output tokens are therefore 100% token-identical to `K=0` for greedy and sampled
//!   requests, text and vision.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use super::super::*;
use crate::verified::{
    ls_gdn_in_buf, ls_gdn_out_buf, ls_layer_touches_gdn, ls_layer_touches_kv, ls_mode_active,
    ls_mode_of, ls_mode_runs_attn, ls_mode_runs_mlp, ls_next_draft_k, ls_plan_ok, GdnBuf,
    LayerSkipMode,
};

/// Name prefix of the drafter's scratch for a tapped step tensor (`engine/insight/`): the
/// drafter's passes write their rows of that tensor there.
pub(super) const DRAFT_TAP_PREFIX: &str = "nc_draft_";

/// The drafter's scratch of tapped tensor `name`.
pub(super) fn draft_tap_name(name: &str) -> String {
    format!("{DRAFT_TAP_PREFIX}{name}")
}

/// Default layer-skip schedule for dense models with `< 48` layers (e.g. Qwen3-8B, 36L).
pub const DEFAULT_SCHEDULE: &str = "keep=0.67,first=4,last=4";
/// Default layer-skip schedule for deep dense models (`>= 48` layers, e.g. Qwen3.8-27B, 64L).
pub const DEFAULT_DEEP_DENSE_SCHEDULE: &str = "keep=0.62,first=4,last=4";
/// Default layer-skip schedule for MoE models (keeps all attention/GDN layers and skips 60% of
/// MoE FFNs, which account for ~96% of per-layer weight bytes).
pub const DEFAULT_MOE_SCHEDULE: &str = "keep=0.40,first=2,last=2,nomlp";

/// Picks the measured default schedule for `spec` when `--layer-skip` is omitted.
pub fn default_schedule(spec: &ModelSpec) -> &'static str {
    if spec.is_moe() {
        DEFAULT_MOE_SCHEDULE
    } else if spec.n_layers >= 48 {
        DEFAULT_DEEP_DENSE_SCHEDULE
    } else {
        DEFAULT_SCHEDULE
    }
}

/// Extra TPC kernel ELF required by layer-skip self-drafting beyond the verify step's own.
pub const LAYER_SKIP_ELFS: &[&str] = &["GAUDIUM_SEL_ELF"];

/// Persistent tensors in layer-skip draft graphs that are bound dynamically per parity/step rather
/// than given a single static buffer in `act_specs`.
pub fn is_bound_tensor(name: &str) -> bool {
    matches!(
        name,
        "tokens" | "ls_tok0" | "ls_tok_out" | "ls_cur_out" | "ls_one"
    ) || name.starts_with("ls_t")
}

/// Resolved per-layer self-drafting plan for a concrete `ModelSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerSkipCfg {
    /// Original user/default schedule string.
    pub spec_str: String,
    /// Per-layer execution mode (`len == spec.n_layers`).
    pub modes: Vec<LayerSkipMode>,
    /// Short deterministic fingerprint of `modes` embedded in recipe names.
    pub sig: String,
    /// Counts validated by `verified::ls_plan_ok`.
    pub active_layers: u64,
    pub active_attn: u64,
    pub active_mlp: u64,
    pub active_kv: u64,
    pub active_gdn: u64,
}

impl LayerSkipCfg {
    /// Parses a schedule string for `spec` and validates it through `verified::ls_plan_ok`.
    ///
    /// Supported schedule syntax:
    /// - `keep=<frac|count>[,first=<a>][,last=<b>][,fullattn][,nomlp]`
    ///   (e.g. `keep=0.5,first=2,last=2`, `keep=12,first=1,last=1`, `keep=0.5,nomlp`)
    /// - `stride=<n>[,first=<a>][,last=<b>][,fullattn][,nomlp]`
    ///   (keeps layers `0..a`, `N-b..N`, and every `n`-th interior layer)
    /// - `fullattn[,first=<a>][,last=<b>][,nomlp]`
    ///   (keeps all full-attention layers plus optional first/last layers; skips other layers)
    /// - `layers=<i,j,k,...>`
    ///   (explicit active layer indices running full layers; all others skipped)
    /// - `attn=<i,j,...>;mlp=<k,l,...>`
    ///   (explicit independent attention/GDN and MLP/MoE active index sets, Draft&Verify style)
    ///
    /// With `nomlp`, layers outside the active set run `LsAttnOnly` (attention/GDN kept, MLP/MoE
    /// skipped) instead of `LsSkip`.
    pub fn parse(spec: &ModelSpec, raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        let s = if s.is_empty() {
            default_schedule(spec)
        } else {
            s
        };
        let n = spec.n_layers as usize;
        if n == 0 {
            return Err("layer-skip: model has 0 layers".into());
        }

        let modes = if s.contains(';') {
            parse_split_masks(n, s)?
        } else if let Some(rest) = s.strip_prefix("layers=") {
            let idx = parse_index_list(n, rest, "layers")?;
            let mut m = vec![LayerSkipMode::LsSkip; n];
            for l in idx {
                m[l] = LayerSkipMode::LsFull;
            }
            m
        } else {
            parse_parametric_schedule(spec, s)?
        };

        Self::from_modes(spec, s.to_string(), modes)
    }

    pub fn from_modes(
        spec: &ModelSpec,
        spec_str: String,
        modes: Vec<LayerSkipMode>,
    ) -> Result<Self, String> {
        let n = spec.n_layers as usize;
        if modes.len() != n {
            return Err(format!(
                "layer-skip: mode count {} does not match model layers {n}",
                modes.len()
            ));
        }
        let mut active_layers = 0u64;
        let mut active_attn = 0u64;
        let mut active_mlp = 0u64;
        let mut active_kv = 0u64;
        let mut active_gdn = 0u64;
        for (l, &m) in modes.iter().enumerate() {
            let is_full = spec.is_full_attention_layer(l);
            if ls_mode_active(m) {
                active_layers += 1;
            }
            if ls_mode_runs_attn(m) {
                active_attn += 1;
            }
            if ls_mode_runs_mlp(m) {
                active_mlp += 1;
            }
            if ls_layer_touches_kv(m, is_full) {
                active_kv += 1;
            }
            if ls_layer_touches_gdn(m, is_full) {
                active_gdn += 1;
            }
        }
        if !ls_plan_ok(n as u64, active_layers, active_attn, active_mlp) {
            return Err(format!(
                "layer-skip schedule '{spec_str}' is invalid for {n} layers \
                 (active={active_layers}, attn={active_attn}, mlp={active_mlp}: must keep at least 1 active layer and skip at least 1 sub-block)"
            ));
        }
        let sig = modes_signature(&modes);
        Ok(Self {
            spec_str,
            modes,
            sig,
            active_layers,
            active_attn,
            active_mlp,
            active_kv,
            active_gdn,
        })
    }

    /// Indices of active GDN layers (each needs one 1-slot draft scratch buffer).
    pub fn active_gdn_layers(&self, spec: &ModelSpec) -> Vec<usize> {
        self.modes
            .iter()
            .enumerate()
            .filter(|&(l, &m)| ls_layer_touches_gdn(m, spec.is_full_attention_layer(l)))
            .map(|(l, _)| l)
            .collect()
    }

    /// Reported aligned GDN draft scratch bytes matching `register_specs`'s per-layer entries.
    pub fn gdn_scratch_bytes(&self, spec: &ModelSpec) -> u64 {
        if spec.n_linear_layers() == 0 {
            return 0;
        }
        let s_bytes = 64u64 * 256 * spec.gdn_v_heads * 4;
        let cs_bytes = spec.gdn_qkv_dim() * 3 * 4;
        let per_layer = align_up(s_bytes.max(256), 256) + align_up(cs_bytes.max(256), 256);
        self.active_gdn * per_layer
    }

    pub fn summary(&self, n_layers: u64) -> String {
        format!(
            "{} (active {}/{n_layers} layers: attn={}/{n_layers} [kv={}, gdn={}], mlp={}/{n_layers}, sig={})",
            self.spec_str,
            self.active_layers,
            self.active_attn,
            self.active_kv,
            self.active_gdn,
            self.active_mlp,
            self.sig
        )
    }
}

fn modes_signature(modes: &[LayerSkipMode]) -> String {
    // Stable 64-bit FNV-1a over mode codes (hex, 12 chars) for recipe naming.
    let mut h: u64 = 0xcbf29ce484222325;
    for &m in modes {
        let code = match m {
            LayerSkipMode::LsSkip => 0u8,
            LayerSkipMode::LsAttnOnly => 1u8,
            LayerSkipMode::LsMlpOnly => 2u8,
            LayerSkipMode::LsFull => 3u8,
        };
        h ^= code as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{:012x}", h & 0xffff_ffff_ffff)
}

fn parse_index_list(n: usize, raw: &str, label: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some((a, b)) = tok.split_once('-') {
            let lo: usize = a
                .trim()
                .parse()
                .map_err(|_| format!("layer-skip {label}: invalid range start '{a}'"))?;
            let hi: usize = b
                .trim()
                .parse()
                .map_err(|_| format!("layer-skip {label}: invalid range end '{b}'"))?;
            if lo > hi || hi >= n {
                return Err(format!(
                    "layer-skip {label}: range {lo}-{hi} out of bounds for {n} layers"
                ));
            }
            for l in lo..=hi {
                out.push(l);
            }
        } else {
            let l: usize = tok
                .parse()
                .map_err(|_| format!("layer-skip {label}: invalid layer index '{tok}'"))?;
            if l >= n {
                return Err(format!(
                    "layer-skip {label}: layer {l} out of bounds for {n} layers"
                ));
            }
            out.push(l);
        }
    }
    Ok(out)
}

fn parse_split_masks(n: usize, s: &str) -> Result<Vec<LayerSkipMode>, String> {
    let mut attn = vec![false; n];
    let mut mlp = vec![false; n];
    let mut saw_attn = false;
    let mut saw_mlp = false;
    for part in s.split(';').map(str::trim).filter(|p| !p.is_empty()) {
        if let Some(rest) = part.strip_prefix("attn=") {
            saw_attn = true;
            for l in parse_index_list(n, rest, "attn")? {
                attn[l] = true;
            }
        } else if let Some(rest) = part.strip_prefix("mlp=") {
            saw_mlp = true;
            for l in parse_index_list(n, rest, "mlp")? {
                mlp[l] = true;
            }
        } else {
            return Err(format!(
                "layer-skip: expected 'attn=<list>;mlp=<list>', got '{part}'"
            ));
        }
    }
    if !saw_attn || !saw_mlp {
        return Err("layer-skip: split mask syntax requires both 'attn=...' and 'mlp=...'".into());
    }
    Ok((0..n).map(|l| ls_mode_of(attn[l], mlp[l])).collect())
}

fn parse_parametric_schedule(spec: &ModelSpec, s: &str) -> Result<Vec<LayerSkipMode>, String> {
    let n = spec.n_layers as usize;
    let mut keep_val: Option<f64> = None;
    let mut stride: Option<usize> = None;
    let mut first: usize = 0;
    let mut last: usize = 0;
    let mut keep_full_attn = false;
    let mut nomlp = false;
    let mut noattn = false;

    for tok in s.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        if tok == "fullattn" {
            keep_full_attn = true;
        } else if tok == "nomlp" {
            nomlp = true;
        } else if tok == "noattn" {
            noattn = true;
        } else if let Some((k, v)) = tok.split_once('=') {
            match k.trim() {
                "keep" => {
                    let f: f64 = v
                        .trim()
                        .parse()
                        .map_err(|_| format!("layer-skip: invalid keep='{v}'"))?;
                    if !f.is_finite() || f <= 0.0 {
                        return Err(format!("layer-skip: keep must be positive, got '{v}'"));
                    }
                    keep_val = Some(f);
                }
                "stride" => {
                    let st: usize = v
                        .trim()
                        .parse()
                        .map_err(|_| format!("layer-skip: invalid stride='{v}'"))?;
                    if st == 0 {
                        return Err("layer-skip: stride must be >= 1".into());
                    }
                    stride = Some(st);
                }
                "first" => {
                    first = v
                        .trim()
                        .parse()
                        .map_err(|_| format!("layer-skip: invalid first='{v}'"))?;
                }
                "last" => {
                    last = v
                        .trim()
                        .parse()
                        .map_err(|_| format!("layer-skip: invalid last='{v}'"))?;
                }
                other => {
                    return Err(format!("layer-skip: unknown schedule parameter '{other}'"));
                }
            }
        } else {
            return Err(format!("layer-skip: unrecognized schedule token '{tok}'"));
        }
    }
    if nomlp && noattn {
        return Err("layer-skip: cannot combine 'nomlp' and 'noattn'".into());
    }

    let mut active = vec![false; n];
    for slot in active.iter_mut().take(first.min(n)) {
        *slot = true;
    }
    for l in n.saturating_sub(last)..n {
        active[l] = true;
    }
    if keep_full_attn {
        for (l, slot) in active.iter_mut().enumerate() {
            if spec.is_full_attention_layer(l) {
                *slot = true;
            }
        }
    }

    let mid_lo = first.min(n);
    let mid_hi = n.saturating_sub(last).max(mid_lo);
    if let Some(st) = stride {
        let mut l = mid_lo;
        while l < mid_hi {
            active[l] = true;
            l += st;
        }
    } else if let Some(kv) = keep_val {
        let target: usize = if kv <= 1.0 {
            ((n as f64) * kv).round().max(1.0) as usize
        } else {
            kv.round() as usize
        };
        let target = target.min(n);
        let cur: usize = active.iter().filter(|&&b| b).count();
        if target > cur {
            let need = target - cur;
            let pool: Vec<usize> = (mid_lo..mid_hi).filter(|&l| !active[l]).collect();
            if need >= pool.len() {
                for l in pool {
                    active[l] = true;
                }
            } else if need > 0 {
                // Evenly spaced interior selection across `pool`.
                for i in 0..need {
                    let pos = (i * pool.len() + pool.len() / 2) / need;
                    active[pool[pos.min(pool.len() - 1)]] = true;
                }
            }
        }
    } else if !keep_full_attn && first == 0 && last == 0 {
        return Err(format!(
            "layer-skip: schedule '{s}' specifies no active layers"
        ));
    }

    let skip_mode = ls_mode_of(nomlp, noattn);

    Ok(active
        .into_iter()
        .map(|on| if on { LayerSkipMode::LsFull } else { skip_mode })
        .collect())
}

// ============================================================================
// Graph builders (reduced-layer 1-token draft steps + device id packing)
// ============================================================================

/// Appends one GDN sub-block for layer-skip drafting (`t = 1`, `flags = 0`, writing `S_out` and
/// `cs_out` while reading `S_in` / `cs_in` of shape `[..., in_ns]` at `slot`).
#[allow(clippy::too_many_arguments)]
fn append_ls_gdn_subblock(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    slot: TensorId,
    in_ns: u64,
    lpfx: &str,
) -> TensorId {
    let hid = spec.hidden;
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    let qkv = spec.gdn_qkv_dim();
    let hvp = spec.gdn_hvp();
    gb.set_fp8_weights(spec.fp8_weights);
    let (qkvz, ba) = append_linear_proj(gb, spec, x, h_pre, lpfx, 1);

    let conv_w =
        gb.get_or_add_persistent_tensor(format!("{lpfx}conv_w"), SynDataType::Float, &[qkv, 4]);
    let conv_b =
        gb.get_or_add_persistent_tensor(format!("{lpfx}conv_b"), SynDataType::Float, &[qkv]);
    let cs_in =
        gb.add_persistent_tensor(format!("{lpfx}cs_in"), SynDataType::Float, &[qkv, 3, in_ns]);
    let cs_out = gb.add_persistent_tensor(format!("{lpfx}cs_out"), SynDataType::Float, &[qkv, 3]);
    gb.mark_kept(cs_out);
    let cs_ckpt =
        gb.add_intermediate(format!("{lpfx}cs_ckpt"), SynDataType::Float, &[qkv, 3, 1]);
    let q = gb.add_intermediate(format!("{lpfx}q"), SynDataType::Float, &[dl, hv, 1]);
    let k = gb.add_intermediate(format!("{lpfx}k"), SynDataType::Float, &[dl, hv, 1]);
    let v = gb.add_intermediate(format!("{lpfx}v"), SynDataType::Float, &[dl, hv, 1]);
    let zero_flag = u32_params(&[0u32]);
    gb.add_node(
        "gaudium_gdn_prep",
        format!("{lpfx}gdn_prep"),
        &[qkvz, conv_w, cs_in, conv_b, slot],
        &[q, k, v, cs_out, cs_ckpt],
        &zero_flag,
    );

    let a_log = gb.get_or_add_persistent_tensor(format!("{lpfx}A_log"), SynDataType::Float, &[hvp]);
    let dt_bias =
        gb.get_or_add_persistent_tensor(format!("{lpfx}dt_bias"), SynDataType::Float, &[hvp]);
    let eg = gb.add_intermediate(format!("{lpfx}eg"), SynDataType::Float, &[hvp, 1]);
    let beta = gb.add_intermediate(format!("{lpfx}beta"), SynDataType::Float, &[hvp, 1]);
    gb.add_node(
        "gaudium_gdn_gate",
        format!("{lpfx}gdn_gate"),
        &[ba, a_log, dt_bias],
        &[eg, beta],
        &[],
    );

    let s_in = gb.add_persistent_tensor(
        format!("{lpfx}S_in"),
        SynDataType::Float,
        &[64, 256, hv, in_ns],
    );
    let s_out =
        gb.add_persistent_tensor(format!("{lpfx}S_out"), SynDataType::Float, &[64, 256, hv]);
    gb.mark_kept(s_out);
    let s_ckpt =
        gb.add_intermediate(format!("{lpfx}S_ckpt"), SynDataType::Float, &[64, 256, hv, 1]);
    let o = gb.add_intermediate(format!("{lpfx}o"), SynDataType::Float, &[dl, hv, 1]);
    gb.add_node(
        "gaudium_gdn_f32",
        format!("{lpfx}gdn"),
        &[s_in, q, k, v, eg, beta, slot],
        &[o, s_out, s_ckpt],
        &zero_flag,
    );

    let norm_w =
        gb.get_or_add_persistent_tensor(format!("{lpfx}norm_w"), SynDataType::Float, &[dl]);
    let core = if super::super::can_fuse_gdn_post_fp8(gb, spec, lpfx, lpfx) {
        let cs = gb.get_or_add_persistent_tensor(format!("{lpfx}core_cs"), SynDataType::Float, &[1]);
        let core_xq =
            gb.add_intermediate(format!("{lpfx}core_xq"), SynDataType::Fp8_143, &[hv * dl, 1]);
        gb.add_node(
            "gaudium_gdn_post_fp8",
            format!("{lpfx}gdn_post"),
            &[o, qkvz, norm_w, cs],
            &[core_xq],
            &zero_flag,
        );
        core_xq
    } else {
        let core = gb.add_intermediate(format!("{lpfx}core"), SynDataType::Bf16, &[hv * dl, 1]);
        gb.add_node(
            "gaudium_gdn_post",
            format!("{lpfx}gdn_post"),
            &[o, qkvz, norm_w],
            &[core],
            &zero_flag,
        );
        core
    };
    add_linear_bf16_interm(
        gb,
        core,
        &format!("{lpfx}W_o"),
        hv * dl,
        hid,
        1,
        &format!("{lpfx}attn"),
    )
}

/// Appends one full-attention sub-block (`t = 1`, returning `attn {hid, 1}` without MLP).
#[allow(clippy::too_many_arguments)]
fn append_ls_attn_subblock(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    lpfx: &str,
    nch: u64,
) -> TensorId {
    let hid = spec.hidden;
    let nh = spec.n_heads;
    let dh = spec.head_dim;
    gb.set_fp8_weights(spec.fp8_weights);
    let (qg, k, v) = append_attn_proj(gb, spec, x, h_pre, lpfx, 1);
    let core = append_attn_core(gb, spec, qg, k, v, cursor, rope_c, rope_s, lpfx, lpfx, 1, nch);
    add_linear_bf16_interm(
        gb,
        core,
        &format!("{lpfx}W_o"),
        nh * dh,
        hid,
        1,
        &format!("{lpfx}attn"),
    )
}

/// Appends the active layers of `cfg` for one 1-token draft pass, returning the fused final-norm
/// hidden vector `h_final {hid, 1}`.
#[allow(clippy::too_many_arguments)]
fn append_ls_layers(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    cfg: &LayerSkipCfg,
    mut x: TensorId,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    gdn_slot: Option<TensorId>,
    gdn_in_ns: u64,
    nch: u64,
) -> TensorId {
    let n_layers = spec.n_layers as usize;
    let active_indices: Vec<usize> = (0..n_layers)
        .filter(|&l| ls_mode_active(cfg.modes[l]))
        .collect();
    let mut h_pre: Option<TensorId> = None;

    for (pos, &l) in active_indices.iter().enumerate() {
        let mode = cfg.modes[l];
        let lpfx = format!("L{l}_");
        let (next_w, next_h) = if let Some(&l2) = active_indices.get(pos + 1) {
            if ls_mode_runs_attn(cfg.modes[l2]) {
                (format!("L{l2}_w_in"), format!("L{l2}_h"))
            } else {
                (format!("L{l2}_w_post"), format!("L{l2}_h2"))
            }
        } else {
            ("w_final".to_string(), "h_final".to_string())
        };
        let wnext = Some((next_w.as_str(), next_h.as_str()));
        let is_full = spec.is_full_attention_layer(l);

        let (out_x, next_hid) = match mode {
            LayerSkipMode::LsSkip => unreachable!("filtered to active layers"),
            LayerSkipMode::LsFull => {
                let attn = if ls_layer_touches_kv(mode, is_full) {
                    append_ls_attn_subblock(gb, spec, x, h_pre, cursor, rope_c, rope_s, &lpfx, nch)
                } else {
                    debug_assert!(ls_layer_touches_gdn(mode, is_full));
                    append_ls_gdn_subblock(
                        gb,
                        spec,
                        x,
                        h_pre,
                        gdn_slot.expect("gdn_slot declared for active GDN layer"),
                        gdn_in_ns,
                        &lpfx,
                    )
                };
                append_post_and_mlp(gb, spec, x, attn, &lpfx, 1, true, wnext)
            }
            LayerSkipMode::LsAttnOnly => {
                let attn = if ls_layer_touches_kv(mode, is_full) {
                    append_ls_attn_subblock(gb, spec, x, h_pre, cursor, rope_c, rope_s, &lpfx, nch)
                } else {
                    debug_assert!(ls_layer_touches_gdn(mode, is_full));
                    append_ls_gdn_subblock(
                        gb,
                        spec,
                        x,
                        h_pre,
                        gdn_slot.expect("gdn_slot declared for active GDN layer"),
                        gdn_in_ns,
                        &lpfx,
                    )
                };
                append_residual_next_norm(gb, spec, x, attn, &lpfx, 1, wnext)
            }
            LayerSkipMode::LsMlpOnly => {
                debug_assert!(ls_mode_runs_mlp(mode));
                let h2 = match h_pre {
                    Some(h) => h,
                    None => {
                        add_rmsnorm(gb, spec, x, &format!("{lpfx}w_post"), &format!("{lpfx}h2"), 1)
                    }
                };
                append_mlp_body(gb, spec, x, h2, &lpfx, 1, true, wnext)
            }
        };
        x = out_x;
        h_pre = next_hid;
    }

    h_pre.expect("ls_plan_ok guarantees at least one active layer producing h_final")
}

/// Appends the LM head and either argmax (greedy) or coupled on-card sampler (sampled) for one
/// draft token, returning the `{1, 1}` i32 output tensor `"ls_tok_out"`.
fn append_ls_readout(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    h_final: TensorId,
    cursor: TensorId,
    sampled: bool,
) -> TensorId {
    let logits = crate::engine::lm_head::add_lm_head(gb, spec, h_final, 1, "ls_logits", true);
    if sampled {
        let at = crate::engine::sampler::SamplerAt {
            base: cursor,
            off: 1,
            role: 0,
        };
        crate::engine::sampler::append_sampler(gb, logits, spec.vocab, 1, &at, "ls_tok_out")
    } else {
        let tok = gb.add_persistent_tensor("ls_tok_out", SynDataType::Int32, &[1, 1]);
        gb.op_argmax_bf16("ls_argmax", logits, tok, 0);
        tok
    }
}

/// Builds the draft-step-0 graph (`d = 0`): selects `ls_tok0 = tokens[a_in]`, advances
/// `ls_cur_out = cursor + 1`, runs active layers at `cursor` reading verified GDN state at `a_in`,
/// and produces `ls_tok_out` = `draft_1`.
#[allow(clippy::too_many_arguments)]
pub fn build_d0_graph(
    spec: &ModelSpec,
    cfg: &LayerSkipCfg,
    lmax: u64,
    nch: u64,
    blk: u64,
    ns: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    let fam = if sampled { "s" } else { "" };
    let mut gb = GraphBuilder::new(format!("g_ls_d0{fam}_{}_C{nch}", cfg.sig));
    gb.set_fp8_weights(spec.fp8_weights);
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }

    let table = gb.get_or_add_persistent_tensor(
        "embed_table",
        SynDataType::Bf16,
        &[spec.hidden, spec.vocab],
    );
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, blk]);
    let a_in = gb.add_persistent_tensor("a_in", SynDataType::Int32, &[1]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let ls_one = gb.get_or_add_persistent_tensor("ls_one", SynDataType::Int32, &[1]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);

    let tok0 = gb.add_persistent_tensor("ls_tok0", SynDataType::Int32, &[1]);
    gb.add_node("gaudium_sel", "ls_sel_tok0", &[tokens, a_in], &[tok0], &[]);
    let cur_out = gb.add_persistent_tensor("ls_cur_out", SynDataType::Int32, &[1]);
    gb.add_node(
        "add_fwd_i32",
        "ls_cur_inc",
        &[cursor, ls_one],
        &[cur_out],
        &[],
    );

    let x0 = gb.add_intermediate("ls_x0", SynDataType::Bf16, &[spec.hidden, 1]);
    gb.op_gather_bf16("ls_embed", table, tok0, x0, 1);

    let gdn_slot = (cfg.active_gdn > 0).then_some(a_in);
    let h_final = append_ls_layers(
        &mut gb, spec, cfg, x0, cursor, rope_c, rope_s, gdn_slot, ns, nch,
    );
    let _ = append_ls_readout(&mut gb, spec, h_final, cursor, sampled);
    gb
}

/// Builds the recursive draft-step graph (`d >= 1`): reads `ids {1}` and `cursor {1}`, advances
/// `ls_cur_out = cursor + 1`, runs active layers reading 1-slot GDN scratch at `zero_slot`, and
/// produces `ls_tok_out` = `draft_{d + 1}`.
#[allow(clippy::too_many_arguments)]
pub fn build_ds_graph(
    spec: &ModelSpec,
    cfg: &LayerSkipCfg,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    let fam = if sampled { "s" } else { "" };
    let mut gb = GraphBuilder::new(format!("g_ls_ds{fam}_{}_C{nch}", cfg.sig));
    gb.set_fp8_weights(spec.fp8_weights);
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
    let ls_one = gb.get_or_add_persistent_tensor("ls_one", SynDataType::Int32, &[1]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    let zero_slot = (cfg.active_gdn > 0)
        .then(|| gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]));

    let cur_out = gb.add_persistent_tensor("ls_cur_out", SynDataType::Int32, &[1]);
    gb.add_node(
        "add_fwd_i32",
        "ls_cur_inc",
        &[cursor, ls_one],
        &[cur_out],
        &[],
    );

    let x0 = gb.add_intermediate("ls_x0", SynDataType::Bf16, &[spec.hidden, 1]);
    gb.op_gather_bf16("ls_embed", table, ids, x0, 1);

    let h_final = append_ls_layers(
        &mut gb, spec, cfg, x0, cursor, rope_c, rope_s, zero_slot, 1, nch,
    );
    let _ = append_ls_readout(&mut gb, spec, h_final, cursor, sampled);
    gb
}

/// Builds the 1-node `concat` recipe that packs `[ls_t0, ls_t1, ..., ls_t{kd}]` into `next_ids {kd+1}`.
pub fn build_pack_graph(kd: u64) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_ls_pack_K{kd}"));
    let mut ins = Vec::with_capacity(kd as usize + 1);
    for j in 0..=kd {
        ins.push(gb.add_persistent_tensor(format!("ls_t{j}"), SynDataType::Int32, &[1]));
    }
    let next = gb.add_persistent_tensor("next_ids", SynDataType::Int32, &[kd + 1]);
    gb.op_concat("ls_pack", &ins, next, 0);
    gb
}

/// Builds the 1-node `gaudium_sel` recipe that copies `tokens[a_in]` into `next_ids {1}` when
/// `kd == 0` (near context end).
pub fn build_pick0_graph(blk: u64, elf_hashes: &[(String, String)]) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_ls_pick0_B{blk}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, blk]);
    let a_in = gb.add_persistent_tensor("a_in", SynDataType::Int32, &[1]);
    let next = gb.add_persistent_tensor("next_ids", SynDataType::Int32, &[1]);
    gb.add_node("gaudium_sel", "ls_pick0", &[tokens, a_in], &[next], &[]);
    gb
}

// ============================================================================
// Runtime state & prepared launches
// ============================================================================

struct DraftStepRecipes {
    d0: CompiledRecipe,
    d0_launches: [PreparedLaunch; 2],
    ds: Option<CompiledRecipe>,
    /// `ds_launches[vp][d - 1]` for `d in 1..kmax`.
    ds_launches: [Vec<PreparedLaunch>; 2],
}

struct PackRecipe {
    recipe: CompiledRecipe,
    launches: [PreparedLaunch; 2],
}

pub struct LayerSkipRt {
    pub cfg: LayerSkipCfg,
    pub blk: u64,
    pub kmax: u64,
    pub ns: u64,
    pub lmax: u64,
    active_gdn_layers: Vec<usize>,
    pending_d0: HashMap<(bool, u64), CompiledRecipe>,
    pending_ds: HashMap<(bool, u64), CompiledRecipe>,
    pending_pack: HashMap<u64, CompiledRecipe>,
    pending_pick0: Option<CompiledRecipe>,
    steps: HashMap<(bool, u64), DraftStepRecipes>,
    packs: HashMap<u64, PackRecipe>,
    pick0: Option<PackRecipe>,
}

impl LayerSkipRt {
    /// Plans and eagerly compiles layer-skip draft recipes (`nch = 1` and `max_chunks`, plus all
    /// pack widths `1..=kmax` and `pick0`), returning `(rt, max_ws)`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        spec: &ModelSpec,
        schedule: &str,
        blk: u64,
        widths: &[u64],
        lmax: u64,
        max_chunks: u64,
        compile_all: bool,
        sampled_steps: bool,
        elf_hashes: &[(String, String)],
        samp_elf_hashes: &[(String, String)],
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        verbose: bool,
    ) -> Result<(Self, u64), String> {
        let cfg = LayerSkipCfg::parse(spec, schedule)?;
        let kmax = blk.saturating_sub(1);
        let active_gdn_layers = cfg.active_gdn_layers(spec);
        let mut max_ws = 0u64;
        let mut pending_d0 = HashMap::new();
        let mut pending_ds = HashMap::new();
        let mut pending_pack = HashMap::new();

        let families: &[bool] = if sampled_steps { &[false, true] } else { &[false] };
        let t0 = Instant::now();
        let mut hits = 0usize;
        let mut built = 0usize;

        for &sampled in families {
            let hashes = if sampled { samp_elf_hashes } else { elf_hashes };
            for nch in crate::core::chunks::recipe_chunk_counts(max_chunks) {
                if !crate::verified::step_chunk_eager(nch, max_chunks, compile_all, true) {
                    continue;
                }
                let r0 = build_d0_graph(spec, &cfg, lmax, nch, blk, blk, hashes, sampled)
                    .compile(Arc::clone(api), cache, driver_version)
                    .map_err(|e| format!("compile ls d0 C={nch}: {e}"))?;
                if r0.from_cache { hits += 1; } else { built += 1; }
                max_ws = max_ws.max(r0.ws_size);
                if crate::verified::step_chunk_eager(nch, max_chunks, false, true) {
                    pending_d0.insert((sampled, nch), r0);
                }
                if kmax > 1 {
                    let rs = build_ds_graph(spec, &cfg, lmax, nch, hashes, sampled)
                        .compile(Arc::clone(api), cache, driver_version)
                        .map_err(|e| format!("compile ls ds C={nch}: {e}"))?;
                    if rs.from_cache { hits += 1; } else { built += 1; }
                    max_ws = max_ws.max(rs.ws_size);
                    if crate::verified::step_chunk_eager(nch, max_chunks, false, true) {
                        pending_ds.insert((sampled, nch), rs);
                    }
                }
            }
        }

        // Pack recipes for every draft width `1..=kmax` (and any listed width's `k`).
        let mut pack_ks: Vec<u64> = widths
            .iter()
            .filter_map(|&t| (t > 1).then_some(t - 1))
            .collect();
        for k in 1..=kmax {
            if !pack_ks.contains(&k) {
                pack_ks.push(k);
            }
        }
        pack_ks.sort_unstable();
        for kd in pack_ks {
            let r = build_pack_graph(kd)
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile ls pack K={kd}: {e}"))?;
            if r.from_cache { hits += 1; } else { built += 1; }
            max_ws = max_ws.max(r.ws_size);
            pending_pack.insert(kd, r);
        }

        let pick0 = build_pick0_graph(blk, elf_hashes)
            .compile(Arc::clone(api), cache, driver_version)
            .map_err(|e| format!("compile ls pick0: {e}"))?;
        if pick0.from_cache { hits += 1; } else { built += 1; }
        max_ws = max_ws.max(pick0.ws_size);

        if verbose {
            eprintln!(
                "[gaudium] layer-skip drafter: {}, gdn_scratch={:.2} MiB; recipes: {hits} cached, {built} compiled ({:.2}s)",
                cfg.summary(spec.n_layers),
                cfg.gdn_scratch_bytes(spec) as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            );
        }

        Ok((
            Self {
                cfg,
                blk,
                kmax,
                ns: blk,
                lmax,
                active_gdn_layers,
                pending_d0,
                pending_ds,
                pending_pack,
                pending_pick0: Some(pick0),
                steps: HashMap::new(),
                packs: HashMap::new(),
                pick0: None,
            },
            max_ws,
        ))
    }

    /// Registers the dedicated layer-skip buffers (constant `ls_one`, parity `sp_tok{0,1}`,
    /// draft token/cursor scalars, and 1-slot per-active-GDN-layer scratch) into `weight_specs`
    /// and `act_specs`.
    pub fn register_specs(
        &self,
        spec: &ModelSpec,
        weight_specs: &mut BTreeMap<String, u64>,
        act_specs: &mut BTreeMap<String, u64>,
    ) {
        weight_specs.insert("ls_one".into(), 4);
        for p in 0..2 {
            act_specs.insert(format!("sp_tok{p}"), self.blk * 4);
            act_specs.insert(format!("ls_cur{p}"), 4);
        }
        for j in 0..=self.kmax {
            act_specs.insert(format!("ls_tok{j}"), 4);
        }
        if spec.n_linear_layers() > 0 {
            let s_bytes = 64u64 * 256 * spec.gdn_v_heads * 4;
            let cs_bytes = spec.gdn_qkv_dim() * 3 * 4;
            for &l in &self.active_gdn_layers {
                act_specs.insert(format!("ls_L{l}_S"), s_bytes);
                act_specs.insert(format!("ls_L{l}_cs"), cs_bytes);
            }
        }
    }

    /// Uploads `ls_one = 1` and prepares all eagerly compiled draft/pack launches.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        &mut self,
        dev: &HpuDevice,
        stage: &mut PinnedBuf,
        weights_addr: &BTreeMap<String, u64>,
        kv_addr: &BTreeMap<String, (u64, u64)>,
        gdn_state: &BTreeMap<usize, GdnLayerState>,
        spec_addr: &BTreeMap<String, u64>,
    ) -> Result<(), String> {
        dev.upload_h2d_chunked(&1i32.to_le_bytes(), spec_addr["ls_one"], stage)
            .map_err(|e| format!("upload ls_one: {e}"))?;

        let d0_keys: Vec<(bool, u64)> = self.pending_d0.keys().copied().collect();
        for key in d0_keys {
            let d0 = self.pending_d0.remove(&key).unwrap();
            let ds = self.pending_ds.remove(&key);
            self.install_draft_chunk(key, d0, ds, dev, weights_addr, kv_addr, gdn_state, spec_addr)?;
        }

        let pack_keys: Vec<u64> = self.pending_pack.keys().copied().collect();
        for kd in pack_keys {
            let mut r = self.pending_pack.remove(&kd).unwrap();
            r.bind_shared_workspace(dev)
                .map_err(|e| format!("bind {} ws: {e}", r.name))?;
            let prep = |vp: usize| -> Result<PreparedLaunch, String> {
                let mut pool = BTreeMap::new();
                for j in 0..=kd {
                    pool.insert(format!("ls_t{j}"), spec_addr[&format!("ls_tok{j}")]);
                }
                pool.insert("next_ids".into(), spec_addr[&format!("sp_ids{vp}")]);
                let exact = select_exact_bindings(&r, &pool)?;
                r.prepare_launch(&exact)
                    .map_err(|e| format!("prepare {} (vp={vp}): {e}", r.name))
            };
            let launches = [prep(0)?, prep(1)?];
            self.packs.insert(kd, PackRecipe { recipe: r, launches });
        }

        if let Some(mut r) = self.pending_pick0.take() {
            r.bind_shared_workspace(dev)
                .map_err(|e| format!("bind {} ws: {e}", r.name))?;
            let prep = |vp: usize| -> Result<PreparedLaunch, String> {
                let mut pool = BTreeMap::new();
                pool.insert("tokens".into(), spec_addr[&format!("sp_tok{vp}")]);
                pool.insert("a_in".into(), spec_addr[&format!("sp_a{vp}")]);
                pool.insert("next_ids".into(), spec_addr[&format!("sp_ids{vp}")]);
                let exact = select_exact_bindings(&r, &pool)?;
                r.prepare_launch(&exact)
                    .map_err(|e| format!("prepare {} (vp={vp}): {e}", r.name))
            };
            let launches = [prep(0)?, prep(1)?];
            self.pick0 = Some(PackRecipe { recipe: r, launches });
        }

        Ok(())
    }

    fn resolve_gdn_buf(
        buf: GdnBuf,
        l: usize,
        st: &GdnLayerState,
        spec_addr: &BTreeMap<String, u64>,
    ) -> (u64, u64) {
        match buf {
            GdnBuf::GbRing0 => (st.s[0], st.cs[0]),
            GdnBuf::GbRing1 => (st.s[1], st.cs[1]),
            GdnBuf::GbScratch => (
                spec_addr[&format!("ls_L{l}_S")],
                spec_addr[&format!("ls_L{l}_cs")],
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_draft_pool(
        &self,
        vp: usize,
        d: u64,
        weights_addr: &BTreeMap<String, u64>,
        kv_addr: &BTreeMap<String, (u64, u64)>,
        gdn_state: &BTreeMap<usize, GdnLayerState>,
        spec_addr: &BTreeMap<String, u64>,
    ) -> BTreeMap<String, u64> {
        let mut pool: BTreeMap<String, u64> = weights_addr.clone();
        for (k, &(v, _)) in kv_addr {
            pool.insert(k.clone(), v);
        }
        for (k, &v) in spec_addr {
            pool.insert(k.clone(), v);
        }
        // [taps] a tapped tensor of the trunk is written to the drafter's own scratch
        for (k, &v) in spec_addr {
            if let Some(t) = k.strip_prefix(DRAFT_TAP_PREFIX) {
                pool.insert(t.to_string(), v);
            }
        }
        let vp_bool = vp != 0;
        if d == 0 {
            pool.insert("tokens".into(), spec_addr[&format!("sp_tok{vp}")]);
            pool.insert("a_in".into(), spec_addr[&format!("sp_a{vp}")]);
            pool.insert("cursor".into(), spec_addr[&format!("sp_cur{vp}")]);
            pool.insert("ls_tok0".into(), spec_addr["ls_tok0"]);
            pool.insert("ls_tok_out".into(), spec_addr["ls_tok1"]);
            pool.insert("ls_cur_out".into(), spec_addr["ls_cur0"]);
        } else {
            let cur_in = ((d - 1) & 1) as usize;
            let cur_out = (d & 1) as usize;
            pool.insert("ids".into(), spec_addr[&format!("ls_tok{d}")]);
            pool.insert("cursor".into(), spec_addr[&format!("ls_cur{cur_in}")]);
            pool.insert("ls_tok_out".into(), spec_addr[&format!("ls_tok{}", d + 1)]);
            pool.insert("ls_cur_out".into(), spec_addr[&format!("ls_cur{cur_out}")]);
        }
        // Verified Bend GDN buffer mapping: preserves verified ring, guarantees no S_in/S_out
        // aliasing, and chains pass d -> pass d + 1.
        let in_role = ls_gdn_in_buf(vp_bool, d);
        let out_role = ls_gdn_out_buf(vp_bool, d);
        for &l in &self.active_gdn_layers {
            let st = &gdn_state[&l];
            let (s_in, cs_in) = Self::resolve_gdn_buf(in_role, l, st, spec_addr);
            let (s_out, cs_out) = Self::resolve_gdn_buf(out_role, l, st, spec_addr);
            pool.insert(format!("L{l}_S_in"), s_in);
            pool.insert(format!("L{l}_cs_in"), cs_in);
            pool.insert(format!("L{l}_S_out"), s_out);
            pool.insert(format!("L{l}_cs_out"), cs_out);
        }
        pool
    }

    #[allow(clippy::too_many_arguments)]
    fn install_draft_chunk(
        &mut self,
        key: (bool, u64),
        mut d0: CompiledRecipe,
        mut ds: Option<CompiledRecipe>,
        dev: &HpuDevice,
        weights_addr: &BTreeMap<String, u64>,
        kv_addr: &BTreeMap<String, (u64, u64)>,
        gdn_state: &BTreeMap<usize, GdnLayerState>,
        spec_addr: &BTreeMap<String, u64>,
    ) -> Result<(), String> {
        d0.bind_shared_workspace(dev)
            .map_err(|e| format!("bind {} ws: {e}", d0.name))?;
        let prep_d0 = |vp: usize| -> Result<PreparedLaunch, String> {
            let pool = self.build_draft_pool(vp, 0, weights_addr, kv_addr, gdn_state, spec_addr);
            let exact = select_exact_bindings(&d0, &pool)?;
            d0.prepare_launch(&exact)
                .map_err(|e| format!("prepare {} (vp={vp}): {e}", d0.name))
        };
        let d0_launches = [prep_d0(0)?, prep_d0(1)?];

        let mut ds_launches = [Vec::new(), Vec::new()];
        if let Some(ref mut r) = ds {
            r.bind_shared_workspace(dev)
                .map_err(|e| format!("bind {} ws: {e}", r.name))?;
            for vp in 0..2 {
                let mut v = Vec::with_capacity(self.kmax.saturating_sub(1) as usize);
                for d in 1..self.kmax {
                    let pool =
                        self.build_draft_pool(vp, d, weights_addr, kv_addr, gdn_state, spec_addr);
                    let exact = select_exact_bindings(r, &pool)?;
                    v.push(
                        r.prepare_launch(&exact)
                            .map_err(|e| format!("prepare {} (vp={vp}, d={d}): {e}", r.name))?,
                    );
                }
                ds_launches[vp] = v;
            }
        }
        self.steps.insert(
            key,
            DraftStepRecipes {
                d0,
                d0_launches,
                ds,
                ds_launches,
            },
        );
        Ok(())
    }

    /// Ensures the draft recipes for `(sampled, nch)` are compiled and launchable.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ensure_chunk(
        &mut self,
        spec: &ModelSpec,
        sampled: bool,
        nch: u64,
        elf_hashes: &[(String, String)],
        samp_elf_hashes: &[(String, String)],
        dev: &HpuDevice,
        cache: &RecipeCache,
        driver_version: &str,
        weights_addr: &BTreeMap<String, u64>,
        kv_addr: &BTreeMap<String, (u64, u64)>,
        gdn_state: &BTreeMap<usize, GdnLayerState>,
        spec_addr: &BTreeMap<String, u64>,
    ) -> Result<(), String> {
        if self.steps.contains_key(&(sampled, nch)) {
            return Ok(());
        }
        let hashes = if sampled { samp_elf_hashes } else { elf_hashes };
        let d0 = build_d0_graph(
            spec,
            &self.cfg,
            self.lmax,
            nch,
            self.blk,
            self.ns,
            hashes,
            sampled,
        )
        .compile(Arc::clone(dev.api()), cache, driver_version)
        .map_err(|e| format!("compile ls d0 C={nch}: {e}"))?;
        let ds = if self.kmax > 1 {
            Some(
                build_ds_graph(spec, &self.cfg, self.lmax, nch, hashes, sampled)
                    .compile(Arc::clone(dev.api()), cache, driver_version)
                    .map_err(|e| format!("compile ls ds C={nch}: {e}"))?,
            )
        } else {
            None
        };
        self.install_draft_chunk(
            (sampled, nch),
            d0,
            ds,
            dev,
            weights_addr,
            kv_addr,
            gdn_state,
            spec_addr,
        )
    }

    /// Caps `want_k` via `verified::ls_next_draft_k` so draft writes and the following verify step
    /// stay within `room` and planned `kmax`.
    pub fn cap_next_k(&self, room: u64, verify_rows: u64, want_k: u64) -> u64 {
        ls_next_draft_k(room, verify_rows, want_k, self.kmax)
    }

    /// Enqueues the `kd` layer-skip draft passes and id pack onto the compute stream for verified
    /// parity `vp` (writing `[bonus, draft_1, ..., draft_{kd}]` into `sp_ids[vp]`).
    pub fn enqueue_draft(
        &self,
        dev: &HpuDevice,
        sampled: bool,
        vp: usize,
        kd: u64,
        nch: u64,
    ) -> Result<(), String> {
        if kd == 0 {
            let pk = self.pick0.as_ref().expect("ls pick0 prepared");
            return pk
                .recipe
                .launch_prepared(dev, &pk.launches[vp])
                .map_err(|e| format!("launch ls pick0 (vp={vp}): {e}"));
        }
        let st = &self.steps[&(sampled, nch)];
        st.d0
            .launch_prepared(dev, &st.d0_launches[vp])
            .map_err(|e| format!("launch ls d0 (vp={vp}, C={nch}): {e}"))?;
        if kd > 1 {
            let ds = st.ds.as_ref().expect("ls ds prepared");
            for d in 1..kd {
                ds.launch_prepared(dev, &st.ds_launches[vp][(d - 1) as usize])
                    .map_err(|e| format!("launch ls ds (vp={vp}, d={d}, C={nch}): {e}"))?;
            }
        }
        let pk = &self.packs[&kd];
        pk.recipe
            .launch_prepared(dev, &pk.launches[vp])
            .map_err(|e| format!("launch ls pack (vp={vp}, K={kd}): {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_spec(n_layers: u64) -> ModelSpec {
        let json = format!(
            r#"{{
              "architectures": ["Qwen3ForCausalLM"],
              "model_type": "qwen3",
              "hidden_size": 4096,
              "intermediate_size": 12288,
              "num_hidden_layers": {n_layers},
              "num_attention_heads": 32,
              "num_key_value_heads": 8,
              "head_dim": 128,
              "vocab_size": 151936,
              "rms_norm_eps": 1e-6,
              "rope_theta": 1000000.0
            }}"#
        );
        ModelSpec::from_config_json(&json).expect("dense spec")
    }

    fn hybrid_spec(n_layers: u64) -> ModelSpec {
        let types: Vec<&str> = (0..n_layers)
            .map(|l| if l % 4 == 3 { "\"full_attention\"" } else { "\"linear_attention\"" })
            .collect();
        let json = format!(
            r#"{{
              "architectures": ["Qwen3_5ForConditionalGeneration"],
              "model_type": "qwen3_5",
              "text_config": {{
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_hidden_layers": {n_layers},
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "layer_types": [{}],
                "vocab_size": 248320,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000000.0
              }}
            }}"#,
            types.join(",")
        );
        ModelSpec::from_config_json(&json).expect("hybrid spec")
    }

    fn has_guid(gb: &GraphBuilder, guid: &str) -> bool {
        gb.node_io_views().iter().any(|n| n.guid == guid)
    }

    fn has_tensor(gb: &GraphBuilder, name: &str) -> bool {
        gb.persistent_tensor_specs().iter().any(|(n, _, _, _)| n == name)
    }

    #[test]
    fn parses_keep_stride_fullattn_nomlp_and_split_schedules() {
        let s36 = dense_spec(36);
        let c = LayerSkipCfg::parse(&s36, "keep=0.5,first=2,last=2").unwrap();
        assert_eq!(c.active_layers, 18);
        assert_eq!(c.active_attn, 18);
        assert_eq!(c.active_mlp, 18);
        assert_eq!(c.active_kv, 18);
        assert_eq!(c.active_gdn, 0);
        assert_eq!(c.modes[0], LayerSkipMode::LsFull);
        assert_eq!(c.modes[1], LayerSkipMode::LsFull);
        assert_eq!(c.modes[34], LayerSkipMode::LsFull);
        assert_eq!(c.modes[35], LayerSkipMode::LsFull);
        assert_eq!(c.gdn_scratch_bytes(&s36), 0);

        let c_nomlp = LayerSkipCfg::parse(&s36, "keep=0.25,first=2,last=2,nomlp").unwrap();
        assert_eq!(c_nomlp.active_layers, 36);
        assert_eq!(c_nomlp.active_attn, 36);
        assert_eq!(c_nomlp.active_mlp, 9);

        let c_split = LayerSkipCfg::parse(&s36, "attn=0-3,35;mlp=0,35").unwrap();
        assert_eq!(c_split.active_attn, 5);
        assert_eq!(c_split.active_mlp, 2);
        assert_eq!(c_split.modes[1], LayerSkipMode::LsAttnOnly);
        assert_eq!(c_split.modes[10], LayerSkipMode::LsSkip);

        let s64 = hybrid_spec(64);
        let c_fa = LayerSkipCfg::parse(&s64, "fullattn,first=2,last=2").unwrap();
        assert_eq!(c_fa.active_kv, 16);
        assert_eq!(c_fa.active_gdn, 3); // layers 0, 1, 62 (63 is fullattn)
        assert!(c_fa.gdn_scratch_bytes(&s64) > 0);
    }

    #[test]
    fn refuses_empty_and_unreduced_schedules() {
        let s36 = dense_spec(36);
        assert!(LayerSkipCfg::parse(&s36, "layers=").is_err());
        assert!(LayerSkipCfg::parse(&s36, "keep=1.0").is_err());
        assert!(LayerSkipCfg::parse(&s36, "layers=0-35").is_err());
        assert!(LayerSkipCfg::parse(&s36, "layers=0,36").is_err());
    }

    #[test]
    fn builds_d0_ds_pack_and_pick0_graphs_for_dense_and_hybrid() {
        let s8 = dense_spec(8);
        let cfg = LayerSkipCfg::parse(&s8, "layers=0,3,7").unwrap();
        let d0 = build_d0_graph(&s8, &cfg, 4096, 1, 5, 5, &[], false);
        assert!(has_guid(&d0, "gaudium_sel"));
        assert!(has_guid(&d0, "add_fwd_i32"));
        assert!(has_tensor(&d0, "L0_W_qg"));
        assert!(has_tensor(&d0, "L3_W_qg"));
        assert!(has_tensor(&d0, "L7_W_qg"));
        assert!(!has_tensor(&d0, "L1_W_qg"));

        let ds = build_ds_graph(&s8, &cfg, 4096, 1, &[], true);
        assert!(has_guid(&ds, "gaudium_samp_final"));
        assert!(!has_tensor(&ds, "L2_W_qg"));

        let s8h = hybrid_spec(8);
        let cfgh = LayerSkipCfg::parse(&s8h, "layers=0,3,7").unwrap();
        let d0h = build_d0_graph(&s8h, &cfgh, 4096, 1, 5, 5, &[], false);
        assert!(has_tensor(&d0h, "L0_S_in"));
        assert!(has_tensor(&d0h, "L0_S_out"));
        assert!(!has_tensor(&d0h, "L1_S_in"));

        let pk = build_pack_graph(4);
        assert_eq!(pk.node_count(), 1);
        let p0 = build_pick0_graph(5, &[]);
        assert_eq!(p0.node_count(), 1);
    }
}
