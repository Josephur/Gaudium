//! Native Multi-Token Prediction (MTP) drafter for Qwen4-MoE (`--spec mtp`).
//!
//! Uses the target checkpoint's own `mtp.*` tensors (`mtp.layers.0.*`, `mtp.pre_fc_norm_*`,
//! `mtp.fc_*`, `mtp.hyper_connection_mixer.*`):
//!
//! ```text
//! row at position p:
//!   R_mtp = W_fc_h . hc_norm(R_last[p]) + broadcast_S(W_fc_e . rms_norm(embed(tok[p + 1])))
//!        -> mtp.layers.0 (4-stream HC + QSA full attention + routed MoE) -> R_mtp_out
//!        -> mtp.hyper_connection_mixer -> lm_head (or draft vocab) -> argmax = draft for tok[p + 2]
//! ```
//!
//! On the card:
//! - **Prefill context** ([`build_q4_mtp_ctx_graph`]): per prefill tile, fuses the last trunk
//!   layer's residual with the prompt tokens shifted by one and writes `M_kcache`, `M_vcache`,
//!   `M_ikcache`, `M_ibcache` (no attention core, MoE, or LM head).
//! - **First block** ([`build_q4_mtp_first_graph`]): once per request after prefill readout, runs
//!   the last prompt position in place (`prompt_len - 1`) with the prefill token, then `kd - 1`
//!   recursive fresh-window QSA drafts to emit `mtp_first_ids {kd + 1}`.
//! - **Speculative step** ([`build_q4_spec_mtp_step_graph_with`]): one monolithic `synLaunch`
//!   combining the target trunk verify (`t` rows) + `gaudium_accept_t` + MTP catch-up of `t` rows
//!   (writing `M_kcache`/`M_vcache`/`M_ikcache`/`M_ibcache`, then picking row `a_out` before
//!   `M_W_o`, MoE, final mixer, and LM head so those run on 1 row) + `kd - 1` recursive
//!   fresh-window QSA drafts -> `next_ids {kd + 1}`.
//!
//! The drafter only proposes: the target verify decides every emitted token, preserving
//! token-identity to K=0.

use std::borrow::Cow;
use std::collections::BTreeMap;

use super::graphs::{
    append_hc_read, append_hc_read_from_xn, append_hc_write, append_hc_write_norm,
    append_q4_qsa_core_at, append_q4_spec_trunk_verify, hc_comb_norm_ok, hc_width,
};
use super::packer::{is_q4_weight_or_table, Qwen4Packer};
use crate::core::qwen4::{
    q4_mtp_slack_rows_checked, validate_q4_mtp_draft_vocab, validate_q4_mtp_drafts,
    validate_q4_mtp_layers,
};
use crate::engine::fp8_pack::ExtPacker;
use crate::engine::moe::{append_moe_sublayer, MOE_GROUP_ROWS};
use crate::engine::packer::WeightPacker;
use crate::engine::qwen3::spec::mtp::draft_vocab_ids;
use crate::engine::qwen3::{add_linear_bf16_interm, KV_CHUNK};
use crate::fp8::f32_to_bf16_rne;
use crate::model_spec::ModelSpec;
use crate::safetensors::SafetensorsStore;
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, TensorId};
use crate::synapse::ops::{as_param_bytes, u32_params, GatherParams};

/// Maximum MTP layers wired by the Qwen4 engine (`mtp.layers.0`).
pub const Q4_MTP_MAX_LAYERS: u64 = 1;
/// Fresh-window slot count (`NF`, multiple of 256 for `gaudium_attn_softmax_fresh`).
pub const Q4_MTP_FRESH_SLOTS: u64 = 256;
/// Maximum drafts chained per step.
pub const Q4_MTP_MAX_DRAFTS: u64 = 15;
/// Default adaptive verify widths for Qwen4-MoE `--spec mtp`.
pub(crate) const Q4_MTP_DEFAULT_WIDTHS: [u64; 2] = [1, 2];

/// Exact Qwen4 MTP global weight / constant table names.
const Q4_MTP_GLOBALS: &[&str] = &[
    "mtp_w_e",
    "mtp_w_h",
    "mtp_W_fc_e",
    "mtp_W_fc_h",
    "mtp_F_hc_norm_w",
    "mtp_F_hc_W_dn",
    "mtp_F_hc_W_up",
    "mtp_fpos",
    "mtp_fz_k",
    "mtp_fz_v",
    "mtp_fz_ik",
    "mtp_W_lmd",
    "mtp_dv_ids",
    "mtp_zero",
];

/// Whether `name` is an MTP KV or QSA indexer cache tensor (`BufKind::Kv`).
pub(crate) fn is_q4_mtp_kv(name: &str) -> bool {
    matches!(name, "M_kcache" | "M_vcache" | "M_ikcache" | "M_ibcache")
}

/// Whether `name` is an MTP weight or constant table (`BufKind::Weight`).
pub(crate) fn is_q4_mtp_weight(name: &str) -> bool {
    if Q4_MTP_GLOBALS.contains(&name) {
        return true;
    }
    name.strip_prefix("M_")
        .is_some_and(|s| is_q4_weight_or_table(&format!("L0_{s}")))
}

/// Additional kernel ELFs required beyond [`super::graphs::qwen4_required_elfs_with`] for Qwen4 MTP.
/// `has_rec` is true whenever `kd >= 2` (recursive fresh-window QSA passes).
pub fn q4_mtp_required_elfs(spec: &ModelSpec, has_rec: bool) -> Vec<&'static str> {
    let mut elfs = vec!["GAUDIUM_ACCEPTT_ELF", "GAUDIUM_SEL_ELF"];
    if has_rec {
        let aprepf = if spec.n_kv_heads == 2 && spec.n_heads == 16 {
            "GAUDIUM_APREPF_G2Q8_ELF"
        } else {
            "GAUDIUM_APREPF_ELF"
        };
        elfs.extend_from_slice(&[
            aprepf,
            "GAUDIUM_QSAPREPF_ELF",
            "GAUDIUM_QSASEL_ELF",
            "GAUDIUM_ASOFTCQ_ELF",
            "GAUDIUM_ASOFTF_ELF",
            "GAUDIUM_ACOMBF_ELF",
        ]);
    }
    elfs
}

/// Validated Qwen4 MTP configuration resolved before touching the card.
#[derive(Debug, Clone)]
pub struct Q4MtpCfg {
    /// Verify widths, narrowest first (every `k` passes `q4_mtp_drafts_fit`).
    pub widths: Vec<u64>,
    /// Drafts produced per step (`*widths.last()`, so any listed width can run next).
    pub kd: u64,
    /// Draft vocabulary rows (`0` = full `lm_head`).
    pub nvd: u64,
    /// Position slack rows past `max_ctx` (`verified::q4_mtp_slack_rows(kd)`).
    pub slack_rows: u64,
}

impl Q4MtpCfg {
    /// Checks the checkpoint's MTP geometry, requested widths (`draft_k`), and draft vocabulary.
    pub fn validate(spec: &ModelSpec, draft_k: &[u64], nvd: u64) -> Result<Self, String> {
        let q4 = spec
            .qwen4
            .as_ref()
            .ok_or_else(|| "Qwen4Engine --spec mtp: missing Qwen4Spec".to_owned())?;
        validate_q4_mtp_layers(q4.mtp_num_hidden_layers, Q4_MTP_MAX_LAYERS)?;
        if (q4.mtp_rope_theta - spec.rope_theta).abs() > 1e-6 * spec.rope_theta.abs().max(1.0) {
            return Err(format!(
                "Qwen4Engine --spec mtp: MTP rope_theta ({}) differs from trunk rope_theta ({})",
                q4.mtp_rope_theta, spec.rope_theta
            ));
        }
        validate_q4_mtp_draft_vocab(nvd, spec.vocab)?;

        let mut widths: Vec<u64> = if draft_k.is_empty() {
            Q4_MTP_DEFAULT_WIDTHS.to_vec()
        } else {
            draft_k.to_vec()
        };
        for &k in &widths {
            validate_q4_mtp_drafts(k, Q4_MTP_MAX_DRAFTS, Q4_MTP_FRESH_SLOTS)?;
        }
        widths.sort_unstable();
        widths.dedup();
        let kd = *widths
            .last()
            .ok_or_else(|| "Qwen4Engine --spec mtp: no verify width configured".to_owned())?;
        let slack_rows = q4_mtp_slack_rows_checked(kd)
            .ok_or_else(|| format!("Qwen4Engine --spec mtp: position slack overflow for K={kd}"))?;
        // Normalize full-vocab nvd to 0 so the graph shares `W_lm` without copying it.
        let nvd = if nvd == spec.vocab { 0 } else { nvd };
        Ok(Self {
            widths,
            kd,
            nvd,
            slack_rows,
        })
    }

    /// Checkpoint slot count required per state buffer (`kd + 1`, the widest step's rows).
    pub fn ckpt_slots(&self) -> u64 {
        self.kd + 1
    }

    pub fn has_rec(&self) -> bool {
        self.kd >= 2
    }
}

// ============================================================================
// Weight packing
// ============================================================================

/// Packs one Qwen4 MTP weight or constant table into its exact device bytes.
///
/// Reuses [`Qwen4Packer`] on a 1-layer `full_attention` clone of `spec` with
/// `text_prefix = "mtp."` for `mtp.layers.0.*` and `mtp.hyper_connection_mixer.*`, so every
/// layout transform (`1/S` HC scaling, lane256 QSA norms, routed/dense MoE) matches the trunk.
pub struct Q4MtpPacker<'a> {
    spec: &'a ModelSpec,
    store: &'a SafetensorsStore,
    nvd: u64,
    pub(crate) mtp_spec: ModelSpec,
}

impl<'a> Q4MtpPacker<'a> {
    pub fn new(store: &'a SafetensorsStore, spec: &'a ModelSpec, nvd: u64) -> Self {
        let mut mtp_spec = spec.clone();
        // Native MTP layer always stays BF16 (`q4_moe_hf8_never_non_trunk`).
        mtp_spec.fp8_weights = false;
        mtp_spec.text_prefix = "mtp.".into();
        mtp_spec.n_layers = 1;
        mtp_spec.layer_types = vec!["full_attention".into()];
        if let Some(q) = mtp_spec.qwen4.as_mut() {
            q.ple_layer_ids.clear();
        }
        Self {
            spec,
            store,
            nvd,
            mtp_spec,
        }
    }

    fn bf16(&self, full: &str, shape: &[u64]) -> Result<Cow<'a, [u8]>, String> {
        let meta = self
            .store
            .get(full)
            .map_err(|e| format!("missing MTP checkpoint tensor '{full}': {e}"))?;
        if meta.shape != shape {
            return Err(format!(
                "MTP tensor '{full}' has shape {:?}, expected {shape:?}",
                meta.shape
            ));
        }
        match meta.dtype.as_str() {
            "BF16" => self
                .store
                .tensor_data(full)
                .map_err(|e| format!("read '{full}': {e}")),
            "F32" => {
                let raw = self
                    .store
                    .tensor_data(full)
                    .map_err(|e| format!("read '{full}': {e}"))?;
                Ok(Cow::Owned(
                    raw.as_chunks::<4>()
                        .0
                        .iter()
                        .flat_map(|&c| f32_to_bf16_rne(f32::from_le_bytes(c)).to_le_bytes())
                        .collect(),
                ))
            }
            other => Err(format!(
                "MTP tensor '{full}' has dtype {other}, expected BF16 or F32"
            )),
        }
    }

    /// Packs `name` (must satisfy [`is_q4_mtp_weight`]). `trunk_packer` is used only when
    /// slicing `mtp_W_lmd` from the trunk's `W_lm` / `embed_table`.
    pub fn pack_weight(
        &self,
        name: &str,
        trunk_packer: &Qwen4Packer<'a>,
    ) -> Result<Cow<'a, [u8]>, String> {
        let q4 = self
            .spec
            .qwen4
            .as_ref()
            .ok_or_else(|| "Q4MtpPacker requires Qwen4Spec".to_owned())?;
        let hid = self.spec.hidden;
        let rw = hc_width(q4.hc_count, hid);
        match name {
            "mtp_w_e" => return self.bf16("mtp.pre_fc_norm_embedding.weight", &[hid]),
            "mtp_w_h" => return self.bf16("mtp.pre_fc_norm_hidden.weight", &[rw]),
            "mtp_W_fc_e" => return self.bf16("mtp.fc_embedding.weight", &[hid, hid]),
            "mtp_W_fc_h" => return self.bf16("mtp.fc_hidden.weight", &[hid, hid]),
            "mtp_fpos" => {
                return Ok(Cow::Owned(
                    (0..Q4_MTP_FRESH_SLOTS as i32)
                        .flat_map(|i| i.to_le_bytes())
                        .collect(),
                ));
            }
            "mtp_fz_k" | "mtp_fz_v" => {
                return Ok(Cow::Owned(vec![
                    0u8;
                    (self.spec.head_dim * Q4_MTP_FRESH_SLOTS * self.spec.n_kv_heads * 2) as usize
                ]));
            }
            "mtp_fz_ik" => {
                return Ok(Cow::Owned(vec![
                    0u8;
                    (q4.indexer_head_dim * Q4_MTP_FRESH_SLOTS * 2) as usize
                ]));
            }
            "mtp_zero" => return Ok(Cow::Owned(vec![0u8; 4])),
            "mtp_W_lmd" => {
                let lm_name = if self.spec.tie_word_embeddings {
                    "embed_table"
                } else {
                    "W_lm"
                };
                let full = trunk_packer.pack_weight(lm_name)?;
                let row = (hid * 2) as usize;
                let ids = draft_vocab_ids(self.spec, self.nvd);
                let mut dst = Vec::with_capacity(ids.len() * row);
                for id in ids {
                    let off = id as usize * row;
                    dst.extend_from_slice(&full[off..off + row]);
                }
                return Ok(Cow::Owned(dst));
            }
            "mtp_dv_ids" => {
                return Ok(Cow::Owned(
                    draft_vocab_ids(self.spec, self.nvd)
                        .into_iter()
                        .flat_map(|id| id.to_le_bytes())
                        .collect(),
                ));
            }
            _ => {}
        }
        // `mtp.hyper_connection_mixer.*` and `mtp.layers.0.*` via `Qwen4Packer` on `mtp_spec`.
        let ext = ExtPacker::new(self.store, &self.mtp_spec, BTreeMap::new(), None);
        let mut base = WeightPacker::new(self.store, &self.mtp_spec);
        base.ext = Some(&ext);
        let mp = Qwen4Packer::with_base(base, &self.mtp_spec);
        let mapped: Cow<'_, str> = match name {
            "mtp_F_hc_norm_w" => Cow::Borrowed("F_hc_norm_w"),
            "mtp_F_hc_W_dn" => Cow::Borrowed("F_hc_W_dn"),
            "mtp_F_hc_W_up" => Cow::Borrowed("F_hc_W_up"),
            _ => {
                let sfx = name
                    .strip_prefix("M_")
                    .ok_or_else(|| format!("unknown Qwen4 MTP weight '{name}'"))?;
                Cow::Owned(format!("L0_{sfx}"))
            }
        };
        // Re-own since `mp` borrows local `ext` / `mtp_spec`.
        mp.pack_weight(&mapped).map(|c| Cow::Owned(c.into_owned()))
    }
}

// ============================================================================
// Graph building blocks
// ============================================================================

/// Appends the Qwen4 MTP input fusion over `t` rows:
/// `R_mtp = W_fc_h . hc_norm(R_in) + broadcast_S(W_fc_e . rms_norm(e))`.
fn append_q4_mtp_fuse(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    e: TensorId,
    r_in: TensorId,
    apfx: &str,
    t: u64,
) -> TensorId {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let rw = hc_width(hc, hid);

    let w_e = gb.get_or_add_persistent_tensor("mtp_w_e", SynDataType::Bf16, &[hid, 1]);
    let w_h = gb.get_or_add_persistent_tensor("mtp_w_h", SynDataType::Bf16, &[hid, hc]);

    let en = gb.add_intermediate(format!("{apfx}en"), SynDataType::Bf16, &[hid, t]);
    gb.add_node("gaudium_hc_norm", format!("{apfx}enorm"), &[e, w_e], &[en], &[]);

    let hn = gb.add_intermediate(format!("{apfx}hn"), SynDataType::Bf16, &[rw, t]);
    gb.add_node("gaudium_hc_norm", format!("{apfx}hnorm"), &[r_in, w_h], &[hn], &[]);

    let fe = add_linear_bf16_interm(gb, en, "mtp_W_fc_e", hid, hid, t, &format!("{apfx}fe"));
    // Synapse layout `{S*H, T}` has `(t * S + s) * H + c`: reshaping to `{H, S*T}` applies
    // `mtp_W_fc_h` identically to every stream of every row in one GEMM.
    let hn_2d = gb.add_intermediate(format!("{apfx}hn2d"), SynDataType::Bf16, &[hid, hc * t]);
    gb.op_reshape(format!("{apfx}hn_rs"), hn, hn_2d);
    let fh_2d =
        add_linear_bf16_interm(gb, hn_2d, "mtp_W_fc_h", hid, hid, hc * t, &format!("{apfx}fh2d"));
    let fh = gb.add_intermediate(format!("{apfx}fh"), SynDataType::Bf16, &[rw, t]);
    gb.op_reshape(format!("{apfx}fh_rs"), fh_2d, fh);

    let fe_exp = gb.add_intermediate(format!("{apfx}fe_exp"), SynDataType::Bf16, &[rw, t]);
    let copies = vec![fe; hc as usize];
    gb.op_concat(format!("{apfx}fe_cat"), &copies, fe_exp, 0);

    let out = gb.add_intermediate(format!("{apfx}fuse_r"), SynDataType::Bf16, &[rw, t]);
    gb.op_add_bf16(format!("{apfx}fuse_add"), fh, fe_exp, out);
    out
}

/// Appends the MTP final hyper-connection mixer, LM head (or draft vocabulary), and argmax for
/// `t = 1` row, returning the predicted token id as `Int32 {1}`.
fn append_q4_mtp_readout(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    r_out: TensorId,
    pre_xn: Option<TensorId>,
    apfx: &str,
    nvd: u64,
) -> TensorId {
    append_q4_mtp_readout_with(gb, spec, r_out, pre_xn, apfx, nvd, "mtp_W_lmd", "mtp_dv_ids")
}

#[allow(clippy::too_many_arguments)]
fn append_q4_mtp_readout_with(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    r_out: TensorId,
    pre_xn: Option<TensorId>,
    apfx: &str,
    nvd: u64,
    dv_head: &str,
    dv_ids: &str,
) -> TensorId {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;

    let (h_final, _) = match pre_xn {
        Some(xn) => append_hc_read_from_xn(gb, xn, "mtp_F_hc_", apfx, hid, hc, lr, false, 1),
        None => append_hc_read(gb, r_out, "mtp_F_hc_", apfx, hid, hc, lr, false, 1),
    };
    let (lm_w, lm_rows) = if nvd > 0 {
        (dv_head, nvd)
    } else if spec.tie_word_embeddings {
        ("embed_table", spec.vocab)
    } else {
        ("W_lm", spec.vocab)
    };
    let logits = add_linear_bf16_interm(
        gb,
        h_final,
        lm_w,
        hid,
        lm_rows,
        1,
        &format!("{apfx}logits"),
    );
    let li = gb.add_intermediate(format!("{apfx}tok_li"), SynDataType::Int32, &[1, 1]);
    gb.op_argmax_bf16(format!("{apfx}argmax"), logits, li, 0);
    let flat = gb.add_intermediate(format!("{apfx}tok_flat"), SynDataType::Int32, &[1]);
    gb.op_reshape(format!("{apfx}tok_rs"), li, flat);
    if nvd == 0 {
        return flat;
    }
    let tab = gb.get_or_add_persistent_tensor(dv_ids, SynDataType::Int32, &[1, nvd]);
    let o2 = gb.add_intermediate(format!("{apfx}dv_o2"), SynDataType::Int32, &[1, 1]);
    gb.add_node(
        "gather_fwd_i32",
        format!("{apfx}dvmap"),
        &[tab, flat],
        &[o2],
        as_param_bytes(&GatherParams { axis: 1 }),
    );
    let tok = gb.add_intermediate(format!("{apfx}tok"), SynDataType::Int32, &[1]);
    gb.op_reshape(format!("{apfx}dv_rs"), o2, tok);
    tok
}

/// Outputs of the in-place QSA front-end (projections + `attn_prep` + `qsa_prep`) for `M_`.
struct MtpQsaPrep {
    qb: TensorId,
    qi: TensorId,
    qg: TensorId,
    kcache: TensorId,
    vcache: TensorId,
    ibcache: TensorId,
}

/// Appends the MTP attention projections (`W_qg`, `W_k`, `W_v`, `W_iqk`), `gaudium_attn_prep`
/// (in-place into `M_kcache`, `M_vcache`), and `gaudium_qsa_prep` (in-place into `M_ikcache`,
/// `M_ibcache`) over `t` rows at `cursor`.
#[allow(clippy::too_many_arguments)]
fn append_q4_mtp_qsa_prep(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    spfx: &str,
    t: u64,
    nch: u64,
    lmax: u64,
) -> MtpQsaPrep {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = crate::core::qwen4::attn_group(nh, nkv);
    let iqk_dim = crate::core::qwen4::qsa_proj_dim(q4.indexer_n_heads, q4.indexer_kv_heads, q4.indexer_head_dim)
        .expect("QSA indexer dims are checked at load");
    let id = q4.indexer_head_dim;
    let nb = crate::core::qwen4::qsa_partition(lmax, q4.indexer_compress_ratio).0;
    let cache_b = nkv * nch;

    let qg = add_linear_bf16_interm(gb, x, "M_W_qg", hid, spec.qg_dim(), t, &format!("{spfx}qg"));
    let k = add_linear_bf16_interm(gb, x, "M_W_k", hid, spec.kv_dim(), t, &format!("{spfx}k"));
    let v = add_linear_bf16_interm(gb, x, "M_W_v", hid, spec.kv_dim(), t, &format!("{spfx}v"));
    let iqk = add_linear_bf16_interm(gb, x, "M_W_iqk", hid, iqk_dim, t, &format!("{spfx}iqk"));

    let qn_w = gb.get_or_add_persistent_tensor("M_qn_w", SynDataType::Float, &[dh]);
    let kn_w = gb.get_or_add_persistent_tensor("M_kn_w", SynDataType::Float, &[dh]);
    let qb = gb.add_intermediate(format!("{spfx}qb"), SynDataType::Bf16, &[dh, gq * t, nkv]);
    let kcache = gb.add_persistent_tensor("M_kcache", SynDataType::Bf16, &[dh, KV_CHUNK, cache_b]);
    let vcache = gb.add_persistent_tensor("M_vcache", SynDataType::Bf16, &[dh, KV_CHUNK, cache_b]);
    gb.mark_kept(kcache);
    gb.mark_kept(vcache);
    let zero_coff = u32_params(&[0u32]);
    gb.add_node(
        "gaudium_attn_prep",
        format!("{spfx}attn_prep"),
        &[qg, k, v, qn_w, kn_w, rope_c, rope_s, cursor],
        &[qb, kcache, vcache],
        &zero_coff,
    );

    let iqn_w = gb.get_or_add_persistent_tensor("M_iqn_w", SynDataType::Float, &[id]);
    let ikn_w = gb.get_or_add_persistent_tensor("M_ikn_w", SynDataType::Float, &[id]);
    let qi = gb.add_intermediate(
        format!("{spfx}qi"),
        SynDataType::Bf16,
        &[id, q4.indexer_n_heads * t],
    );
    let ikcache = gb.add_persistent_tensor("M_ikcache", SynDataType::Bf16, &[id, lmax]);
    let ibcache = gb.add_persistent_tensor("M_ibcache", SynDataType::Bf16, &[id, nb]);
    gb.mark_kept(ikcache);
    gb.mark_kept(ibcache);
    gb.add_node(
        "gaudium_qsa_prep",
        format!("{spfx}qsa_prep"),
        &[iqk, iqn_w, ikn_w, rope_c, rope_s, cursor],
        &[qi, ikcache, ibcache],
        &zero_coff,
    );

    MtpQsaPrep {
        qb,
        qi,
        qg,
        kcache,
        vcache,
        ibcache,
    }
}

/// Finishes `M_W_o` + HC write + `M_mhc` + MoE + HC write (fusing with `mtp_F_hc_norm_w`) on 1 row,
/// returning `(r_mtp_out {RW, 1}, opt_next_xn)`.
#[allow(clippy::too_many_arguments)]
fn append_q4_mtp_layer_tail_t1(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    r_in: TensorId,
    inj_attn: TensorId,
    core: TensorId,
    apfx: &str,
) -> (TensorId, Option<TensorId>) {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let rw = hc_width(hc, hid);
    let fuse_hc = hc_comb_norm_ok(hid, hc);

    let attn_out = add_linear_bf16_interm(
        gb,
        core,
        "M_W_o",
        spec.n_heads * spec.head_dim,
        hid,
        1,
        &format!("{apfx}attn"),
    );
    let (r_mid, mhc_xn) = if fuse_hc {
        let (rm, xn) = append_hc_write_norm(
            gb,
            r_in,
            attn_out,
            inj_attn,
            "M_mhc_norm_w",
            &format!("{apfx}ahc_"),
            &format!("{apfx}r_mid"),
            false,
            &format!("{apfx}mhc_xn"),
            hid,
            hc,
            1,
        );
        (rm, Some(xn))
    } else {
        let rm = append_hc_write(
            gb,
            r_in,
            attn_out,
            inj_attn,
            &format!("{apfx}ahc_"),
            &format!("{apfx}r_mid"),
            false,
            rw,
            1,
        );
        (rm, None)
    };

    let (x_mlp, inj_mlp) = match mhc_xn {
        Some(xn) => append_hc_read_from_xn(
            gb,
            xn,
            "M_mhc_",
            &format!("{apfx}mhc_"),
            hid,
            hc,
            lr,
            true,
            1,
        ),
        None => append_hc_read(
            gb,
            r_mid,
            "M_mhc_",
            &format!("{apfx}mhc_"),
            hid,
            hc,
            lr,
            true,
            1,
        ),
    };
    let mlp_out = append_moe_sublayer(gb, spec, x_mlp, "M_", apfx, 1, true, MOE_GROUP_ROWS, true);
    let inj_mlp = inj_mlp.expect("mlp HC combine");
    if fuse_hc {
        let (r_out, f_xn) = append_hc_write_norm(
            gb,
            r_mid,
            mlp_out,
            inj_mlp,
            "mtp_F_hc_norm_w",
            &format!("{apfx}mhc_"),
            &format!("{apfx}R_out"),
            false,
            &format!("{apfx}F_xn"),
            hid,
            hc,
            1,
        );
        (r_out, Some(f_xn))
    } else {
        let r_out = append_hc_write(
            gb,
            r_mid,
            mlp_out,
            inj_mlp,
            &format!("{apfx}mhc_"),
            &format!("{apfx}R_out"),
            false,
            rw,
            1,
        );
        (r_out, None)
    }
}

/// Output of one recursive MTP draft pass.
struct RecDraftOut {
    r_out: TensorId,
    tok: TensorId,
    kf: TensorId,
    vf: TensorId,
    ikf: TensorId,
}

/// Appends one recursive MTP draft pass (`t = 1`) using fresh-window QSA attention:
/// reads committed history `< big_cursor` from `(kcache, vcache, ibcache)` with QSA mode-1
/// top-K selection and attends to this step's earlier drafts in `(kf_in, vf_in)` (slots `0..=slot`).
#[allow(clippy::too_many_arguments)]
fn append_q4_mtp_rec_draft(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    prev_r: TensorId,
    prev_tok: TensorId,
    kf_in: TensorId,
    vf_in: TensorId,
    ikf_in: TensorId,
    pos_cursor: TensorId,
    big_cursor: TensorId,
    pos_off: u32,
    slot: u32,
    apfx: &str,
    kcache: TensorId,
    vcache: TensorId,
    ibcache: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    nch: u64,
    lmax: u64,
    nvd: u64,
) -> RecDraftOut {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = crate::core::qwen4::attn_group(nh, nkv);
    let id = q4.indexer_head_dim;
    let iqk_dim = crate::core::qwen4::qsa_proj_dim(q4.indexer_n_heads, q4.indexer_kv_heads, id)
        .expect("QSA indexer dims are checked at load");
    let nblk = crate::core::qwen4::qsa_partition(q4.indexer_budget, q4.indexer_compress_ratio).0;
    let nb = crate::core::qwen4::qsa_partition(lmax, q4.indexer_compress_ratio).0;
    let nw = lmax.div_ceil(2048);
    let nf = Q4_MTP_FRESH_SLOTS;
    let cache_b = nkv * nch;

    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let zero = gb.get_or_add_persistent_tensor("mtp_zero", SynDataType::Int32, &[1]);
    let fpos = gb.get_or_add_persistent_tensor("mtp_fpos", SynDataType::Int32, &[nf]);

    let e = gb.add_intermediate(format!("{apfx}e"), SynDataType::Bf16, &[hid, 1]);
    gb.op_gather_bf16(format!("{apfx}embed"), table, prev_tok, e, 1);
    let r_in = append_q4_mtp_fuse(gb, spec, e, prev_r, apfx, 1);

    let (x_attn, inj_attn) = append_hc_read(
        gb,
        r_in,
        "M_ahc_",
        &format!("{apfx}ahc_"),
        hid,
        hc,
        lr,
        true,
        1,
    );
    let qg = add_linear_bf16_interm(gb, x_attn, "M_W_qg", hid, spec.qg_dim(), 1, &format!("{apfx}qg"));
    let k = add_linear_bf16_interm(gb, x_attn, "M_W_k", hid, spec.kv_dim(), 1, &format!("{apfx}k"));
    let v = add_linear_bf16_interm(gb, x_attn, "M_W_v", hid, spec.kv_dim(), 1, &format!("{apfx}v"));
    let iqk = add_linear_bf16_interm(gb, x_attn, "M_W_iqk", hid, iqk_dim, 1, &format!("{apfx}iqk"));

    // 1. Fresh-window KV prep (copies kf_in/vf_in and writes `slot`)
    let qn_w = gb.get_or_add_persistent_tensor("M_qn_w", SynDataType::Float, &[dh]);
    let kn_w = gb.get_or_add_persistent_tensor("M_kn_w", SynDataType::Float, &[dh]);
    let qb = gb.add_intermediate(format!("{apfx}qb"), SynDataType::Bf16, &[dh, gq, cache_b]);
    let qb_f = gb.add_intermediate(format!("{apfx}qb_f"), SynDataType::Bf16, &[dh, gq, nkv]);
    let kf = gb.add_intermediate(format!("{apfx}kf"), SynDataType::Bf16, &[dh, nf, nkv]);
    let vf = gb.add_intermediate(format!("{apfx}vf"), SynDataType::Bf16, &[dh, nf, nkv]);
    gb.add_node(
        "gaudium_attn_prep",
        format!("{apfx}attn_prep"),
        &[qg, k, v, qn_w, kn_w, rope_c, rope_s, pos_cursor, kf_in, vf_in],
        &[qb, qb_f, kf, vf],
        &u32_params(&[pos_off, slot, KV_CHUNK as u32]),
    );

    // 2. Fresh-window QSA indexer prep + mode-1 block selection over `< big_cursor`
    let iqn_w = gb.get_or_add_persistent_tensor("M_iqn_w", SynDataType::Float, &[id]);
    let ikn_w = gb.get_or_add_persistent_tensor("M_ikn_w", SynDataType::Float, &[id]);
    let qi = gb.add_intermediate(format!("{apfx}qi"), SynDataType::Bf16, &[id, q4.indexer_n_heads]);
    let ikf = gb.add_intermediate(format!("{apfx}ikf"), SynDataType::Bf16, &[id, nf]);
    gb.add_node(
        "gaudium_qsa_prep",
        format!("{apfx}qsa_prep"),
        &[iqk, iqn_w, ikn_w, rope_c, rope_s, pos_cursor, ikf_in],
        &[qi, ikf],
        &u32_params(&[pos_off, slot]),
    );
    let isc = gb.add_intermediate(format!("{apfx}isc"), SynDataType::Float, &[nb, q4.indexer_n_heads]);
    gb.op_gemm(format!("{apfx}qsa_dot"), qi, ibcache, isc, false, true);
    let iss = gb.add_intermediate(format!("{apfx}iss"), SynDataType::Float, &[nb, 1]);
    let qsa_params = u32_params(&[pos_off, 1u32, nblk as u32]); // coff, mode=1 (FRESH), nblk
    gb.add_node(
        "gaudium_qsa_score",
        format!("{apfx}qsa_score"),
        &[isc, pos_cursor, big_cursor],
        &[iss],
        &qsa_params,
    );
    let qsel = gb.add_intermediate(format!("{apfx}qsel"), SynDataType::Int32, &[64, nw, 1]);
    gb.add_node(
        "gaudium_qsa_select",
        format!("{apfx}qsa_select"),
        &[iss, pos_cursor, big_cursor],
        &[qsel],
        &qsa_params,
    );

    // 3. Big-cache attention masked by `pos < big_cursor` AND `qsel` (mode 1)
    let scores = gb.add_intermediate(format!("{apfx}scores"), SynDataType::Float, &[KV_CHUNK, gq, cache_b]);
    gb.op_batch_gemm(format!("{apfx}qk"), qb, kcache, scores, false, true);
    let pm = gb.add_intermediate(format!("{apfx}P"), SynDataType::Bf16, &[KV_CHUNK, gq, cache_b]);
    let stats = gb.add_intermediate(
        format!("{apfx}stats"),
        SynDataType::Float,
        &[64, 2, gq, cache_b],
    );
    // params: T=1, nch, coff=0, mode=1, fast=0, pbase=0, qfull=0
    gb.add_node(
        "gaudium_attn_softmax_chunk",
        format!("{apfx}softmax"),
        &[scores, big_cursor, qsel],
        &[pm, stats],
        &u32_params(&[1, nch as u32, 0, 1, 0, 0, 0]),
    );
    let ao_part = gb.add_intermediate(format!("{apfx}ao_part"), SynDataType::Float, &[dh, gq, cache_b]);
    gb.op_batch_gemm(format!("{apfx}pv"), pm, vcache, ao_part, false, false);

    // 4. Fresh-window attention over slots `0..=slot`
    let sf = gb.add_intermediate(format!("{apfx}scores_f"), SynDataType::Float, &[nf, gq, nkv]);
    gb.op_batch_gemm(format!("{apfx}qk_f"), qb_f, kf, sf, false, true);
    let pf = gb.add_intermediate(format!("{apfx}P_f"), SynDataType::Bf16, &[nf, gq, nkv]);
    let stf = gb.add_intermediate(format!("{apfx}stats_f"), SynDataType::Float, &[64, 2, gq, nkv]);
    gb.add_node(
        "gaudium_attn_softmax_fresh",
        format!("{apfx}softmax_f"),
        &[sf, fpos, zero],
        &[pf, stf],
        &u32_params(&[1, slot]),
    );
    let aof = gb.add_intermediate(format!("{apfx}ao_f"), SynDataType::Float, &[dh, gq, nkv]);
    gb.op_batch_gemm(format!("{apfx}pv_f"), pf, vf, aof, false, false);

    // 5. Combine big-cache and fresh-window partials + output gate
    let ao = gb.add_intermediate(format!("{apfx}ao"), SynDataType::Float, &[dh, gq, nkv]);
    gb.add_node(
        "gaudium_attn_combine",
        format!("{apfx}combine"),
        &[ao_part, stats, aof, stf],
        &[ao],
        &u32_params(&[nch as u32]),
    );
    let core = gb.add_intermediate(format!("{apfx}core"), SynDataType::Bf16, &[nh * dh, 1]);
    gb.add_node("gaudium_attn_post_f32", format!("{apfx}attn_post"), &[ao, qg], &[core], &[]);

    // 6. W_o + HC + MoE + final HC mixer + readout
    let (r_out, f_xn) = append_q4_mtp_layer_tail_t1(
        gb,
        spec,
        r_in,
        inj_attn.expect("attn HC combine"),
        core,
        apfx,
    );
    let tok = append_q4_mtp_readout(gb, spec, r_out, f_xn, &format!("{apfx}F_"), nvd);
    RecDraftOut {
        r_out,
        tok,
        kf,
        vf,
        ikf,
    }
}

/// Runs `kd - 1` recursive drafts starting from `(r1, d1)` at `pos_cursor` / `big_cursor`.
#[allow(clippy::too_many_arguments)]
fn append_q4_mtp_rec_chain(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    r1: TensorId,
    d1: TensorId,
    pos_cursor: TensorId,
    big_cursor: TensorId,
    kd: u64,
    kcache: TensorId,
    vcache: TensorId,
    ibcache: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    nch: u64,
    lmax: u64,
    nvd: u64,
) -> Vec<TensorId> {
    let mut drafts = vec![d1];
    if kd < 2 {
        return drafts;
    }
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let nf = Q4_MTP_FRESH_SLOTS;
    let mut kf = gb.get_or_add_persistent_tensor(
        "mtp_fz_k",
        SynDataType::Bf16,
        &[spec.head_dim, nf, spec.n_kv_heads],
    );
    let mut vf = gb.get_or_add_persistent_tensor(
        "mtp_fz_v",
        SynDataType::Bf16,
        &[spec.head_dim, nf, spec.n_kv_heads],
    );
    let mut ikf = gb.get_or_add_persistent_tensor(
        "mtp_fz_ik",
        SynDataType::Bf16,
        &[q4.indexer_head_dim, nf],
    );
    let mut prev_r = r1;
    let mut prev_tok = d1;
    for d in 2..=kd {
        let off = (d - 2) as u32;
        let out = append_q4_mtp_rec_draft(
            gb,
            spec,
            prev_r,
            prev_tok,
            kf,
            vf,
            ikf,
            pos_cursor,
            big_cursor,
            off,
            off,
            &format!("Md{d}_"),
            kcache,
            vcache,
            ibcache,
            rope_c,
            rope_s,
            nch,
            lmax,
            nvd,
        );
        prev_r = out.r_out;
        prev_tok = out.tok;
        kf = out.kf;
        vf = out.vf;
        ikf = out.ikf;
        drafts.push(out.tok);
    }
    drafts
}

// ============================================================================
// Top-level recipes
// ============================================================================

/// Prefill context pass for one tile of `t` rows: writes `M_kcache`, `M_vcache`, `M_ikcache`,
/// `M_ibcache` from the trunk's last residual (`R_in`, bound at launch) and the tile's next
/// tokens (`mtp_ctx_ids`).
pub fn build_q4_mtp_ctx_graph(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_q4_mtp_ctx_graph_inner(spec, t, lmax, nch, elf_hashes, false)
}

/// Image form of [`build_q4_mtp_ctx_graph`]: takes pre-spliced 1-stream embeddings `x0 {H, t}`
/// (gathered from `mtp_ctx_ids` with vision embeddings overwritten at shifted image-pad rows)
/// instead of embedding `mtp_ctx_ids` inside the graph.
pub fn build_q4_mtp_ctx_graph_image(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_q4_mtp_ctx_graph_inner(spec, t, lmax, nch, elf_hashes, true)
}

fn build_q4_mtp_ctx_graph_inner(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
    image: bool,
) -> GraphBuilder {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let rw = hc_width(hc, hid);

    let form = if image { "ctxi" } else { "ctx" };
    let mut gb = GraphBuilder::new(format!("g_q4_mtp_{form}_T{t}_C{nch}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let r_in = gb.add_persistent_tensor("R_in", SynDataType::Bf16, &[rw, t]);
    let ids = (!image).then(|| gb.add_persistent_tensor("mtp_ctx_ids", SynDataType::Int32, &[t]));
    let cursor = gb.add_persistent_tensor("ctx_cursor", SynDataType::Int32, &[1]);
    let table = (!image).then(|| {
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab])
    });
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);

    let e = if let (Some(table), Some(ids)) = (table, ids) {
        let e = gb.add_intermediate("mc_e", SynDataType::Bf16, &[hid, t]);
        gb.op_gather_bf16("mc_embed", table, ids, e, 1);
        e
    } else {
        gb.add_persistent_tensor("x0", SynDataType::Bf16, &[hid, t])
    };
    let r_mtp = append_q4_mtp_fuse(&mut gb, spec, e, r_in, "mc_", t);
    let (x_attn, _) = append_hc_read(&mut gb, r_mtp, "M_ahc_", "mc_ahc_", hid, hc, lr, false, t);
    let _ = append_q4_mtp_qsa_prep(&mut gb, spec, x_attn, cursor, rope_c, rope_s, "mc_", t, nch, lmax);
    gb
}

/// First-block recipe (once per request after prefill readout): runs the last prompt position
/// (`mtp_cur0 = prompt_len - 1`, `R_last`, `mtp_tok0 = first`) in place, then `kd - 1` recursive
/// drafts at `mtp_cur_big = prompt_len`, writing `mtp_first_ids {kd + 1}`.
pub fn build_q4_mtp_first_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    kd: u64,
    nvd: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_q4_mtp_first_graph_with_head(
        spec,
        lmax,
        nch,
        kd,
        nvd,
        "mtp_W_lmd",
        "mtp_dv_ids",
        elf_hashes,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_q4_mtp_first_graph_with_head(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    kd: u64,
    nvd: u64,
    dv_head: &str,
    dv_ids: &str,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let rw = hc_width(hc, hid);

    let tag = if dv_head == "mtp_W_lmd" { "" } else { "_df" };
    let mut gb = GraphBuilder::new(format!("g_q4_mtp_first_K{kd}_V{nvd}{tag}_C{nch}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let r_last = gb.add_persistent_tensor("R_last", SynDataType::Bf16, &[rw, 1]);
    let tok0 = gb.add_persistent_tensor("mtp_tok0", SynDataType::Int32, &[1]);
    let cur0 = gb.add_persistent_tensor("mtp_cur0", SynDataType::Int32, &[1]);
    let cur_big = if kd >= 2 {
        Some(gb.add_persistent_tensor("mtp_cur_big", SynDataType::Int32, &[1]))
    } else {
        None
    };
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);

    let e0 = gb.add_intermediate("mf_e0", SynDataType::Bf16, &[hid, 1]);
    gb.op_gather_bf16("mf_embed", table, tok0, e0, 1);
    let r_in = append_q4_mtp_fuse(&mut gb, spec, e0, r_last, "mf_", 1);
    let (x_attn, inj_attn) = append_hc_read(&mut gb, r_in, "M_ahc_", "mf_ahc_", hid, hc, lr, true, 1);
    let prep = append_q4_mtp_qsa_prep(&mut gb, spec, x_attn, cur0, rope_c, rope_s, "mf_", 1, nch, lmax);
    // Run the full QSA core + W_o + HC + MoE + readout for row 0 (`t = 1`).
    let attn_out = append_q4_qsa_core_at(
        &mut gb,
        spec,
        prep.qb,
        prep.qi,
        prep.qg,
        prep.kcache,
        prep.vcache,
        prep.ibcache,
        cur0,
        0,
        "M_",
        "mf_",
        1,
        lmax,
    );
    let fuse_hc = hc_comb_norm_ok(hid, hc);
    let inj_attn = inj_attn.expect("attn HC combine");
    let (r_mid, mhc_xn) = if fuse_hc {
        let (rm, xn) = append_hc_write_norm(
            &mut gb,
            r_in,
            attn_out,
            inj_attn,
            "M_mhc_norm_w",
            "mf_ahc_",
            "mf_r_mid",
            false,
            "mf_mhc_xn",
            hid,
            hc,
            1,
        );
        (rm, Some(xn))
    } else {
        let rm = append_hc_write(
            &mut gb,
            r_in,
            attn_out,
            inj_attn,
            "mf_ahc_",
            "mf_r_mid",
            false,
            rw,
            1,
        );
        (rm, None)
    };
    let (x_mlp, inj_mlp) = match mhc_xn {
        Some(xn) => append_hc_read_from_xn(&mut gb, xn, "M_mhc_", "mf_mhc_", hid, hc, lr, true, 1),
        None => append_hc_read(&mut gb, r_mid, "M_mhc_", "mf_mhc_", hid, hc, lr, true, 1),
    };
    let mlp_out = append_moe_sublayer(&mut gb, spec, x_mlp, "M_", "mf_", 1, true, MOE_GROUP_ROWS, true);
    let inj_mlp = inj_mlp.expect("mlp HC combine");
    let (r1, f_xn) = if fuse_hc {
        let (ro, xn) = append_hc_write_norm(
            &mut gb,
            r_mid,
            mlp_out,
            inj_mlp,
            "mtp_F_hc_norm_w",
            "mf_mhc_",
            "mf_R_out",
            false,
            "mf_F_xn",
            hid,
            hc,
            1,
        );
        (ro, Some(xn))
    } else {
        let ro = append_hc_write(
            &mut gb,
            r_mid,
            mlp_out,
            inj_mlp,
            "mf_mhc_",
            "mf_R_out",
            false,
            rw,
            1,
        );
        (ro, None)
    };
    let d1 = append_q4_mtp_readout_with(&mut gb, spec, r1, f_xn, "mf_F_", nvd, dv_head, dv_ids);

    let drafts = if let Some(cb) = cur_big {
        append_q4_mtp_rec_chain(
            &mut gb,
            spec,
            r1,
            d1,
            cb,
            cb,
            kd,
            prep.kcache,
            prep.vcache,
            prep.ibcache,
            rope_c,
            rope_s,
            nch,
            lmax,
            nvd,
        )
    } else {
        vec![d1]
    };
    let mut all_ids = Vec::with_capacity(kd as usize + 1);
    all_ids.push(tok0);
    all_ids.extend(drafts);
    let out = gb.add_persistent_tensor("mtp_first_ids", SynDataType::Int32, &[kd + 1]);
    gb.op_concat("mf_first_ids", &all_ids, out, 0);
    gb
}

/// Appends 1-row MTP catch-up (`t` rows QSA prep + gathered sparse core, then pick accepted row
/// `a_out` for `M_W_o`, MoE, final HC mixer, and readout), returning `(r1, d1, kcache, vcache, ibcache)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn append_q4_mtp_catchup_d1(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    r_last: TensorId,
    tokens: TensorId,
    cursor: TensorId,
    a_out: TensorId,
    t: u64,
    nch: u64,
    lmax: u64,
    nvd: u64,
    dv_head: &str,
    dv_ids: &str,
) -> (TensorId, TensorId, TensorId, TensorId, TensorId) {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let rw = hc_width(hc, hid);
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = crate::core::qwen4::attn_group(nh, nkv);
    let nblk = crate::core::qwen4::qsa_partition(q4.indexer_budget, q4.indexer_compress_ratio).0;
    let g_slots = crate::core::qwen4::qsa_gather_slots_checked(nblk).expect("QSA gather slots");
    let nb = crate::core::qwen4::qsa_partition(lmax, q4.indexer_compress_ratio).0;
    let nw = lmax.div_ceil(2048);
    let nbw = nb.div_ceil(2048);
    let bt = nkv * t;

    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    let zero = gb.get_or_add_persistent_tensor("mtp_zero", SynDataType::Int32, &[1]);

    // 1. MTP catch-up across all `t` verified rows: write K/V/indexer caches and compute QSA `core`
    let c_ids = gb.add_intermediate("mtp_c_ids", SynDataType::Int32, &[t]);
    gb.add_node("gaudium_sel", "mtp_c_ids_sel", &[tokens, zero], &[c_ids], &[]);
    let e = gb.add_intermediate("Mc_e", SynDataType::Bf16, &[hid, t]);
    gb.op_gather_bf16("Mc_embed", table, c_ids, e, 1);
    let r_mtp_in = append_q4_mtp_fuse(gb, spec, e, r_last, "Mc_", t);
    let (x_attn, inj_attn) =
        append_hc_read(gb, r_mtp_in, "M_ahc_", "Mc_ahc_", hid, hc, lr, true, t);
    let prep = append_q4_mtp_qsa_prep(
        gb, spec, x_attn, cursor, rope_c, rope_s, "Mc_", t, nch, lmax,
    );

    // Gathered QSA sparse core up through `gaudium_attn_post_f32` -> 2D `core {nh*dh, t}`.
    let isc = gb.add_intermediate("Mc_isc", SynDataType::Float, &[nb, q4.indexer_n_heads * t]);
    gb.op_gemm("Mc_qsa_dot", prep.qi, prep.ibcache, isc, false, true);
    let iss = gb.add_intermediate("Mc_iss", SynDataType::Float, &[nb, t]);
    let qsa_sel_params = u32_params(&[0u32, 0u32, nblk as u32]);
    gb.add_node(
        "gaudium_qsa_score",
        "Mc_qsa_score",
        &[isc, cursor, cursor],
        &[iss],
        &qsa_sel_params,
    );
    let qsel = gb.add_intermediate("Mc_qsel", SynDataType::Int32, &[64, nw, t]);
    let qbm = gb.add_intermediate("Mc_qbm", SynDataType::Int32, &[64, nbw, t]);
    gb.add_node(
        "gaudium_qsa_select",
        "Mc_qsa_select",
        &[iss, cursor, cursor],
        &[qsel, qbm],
        &qsa_sel_params,
    );
    let q2 = gb.add_intermediate("Mc_q2", SynDataType::Bf16, &[dh, gq, bt]);
    let kg = gb.add_intermediate("Mc_kg", SynDataType::Bf16, &[dh, g_slots, bt]);
    let vg = gb.add_intermediate("Mc_vg", SynDataType::Bf16, &[dh, g_slots, bt]);
    gb.add_node(
        "gaudium_qsa_gather",
        "Mc_qsa_gather",
        &[prep.qb, prep.kcache, prep.vcache, qbm, cursor],
        &[q2, kg, vg],
        &u32_params(&[0u32, nblk as u32]),
    );
    let scores = gb.add_intermediate("Mc_scores", SynDataType::Float, &[g_slots, gq, bt]);
    gb.op_batch_gemm("Mc_qk", q2, kg, scores, false, true);
    let pm = gb.add_intermediate("Mc_P", SynDataType::Bf16, &[g_slots, gq, bt]);
    let stats = gb.add_intermediate("Mc_stats", SynDataType::Float, &[64, 2, gq, bt]);
    gb.add_node(
        "gaudium_qsa_sp_softmax",
        "Mc_qsa_soft",
        &[scores, cursor],
        &[pm, stats],
        &u32_params(&[t as u32, 0u32, nblk as u32]),
    );
    let ao_part = gb.add_intermediate("Mc_ao_part", SynDataType::Float, &[dh, gq, bt]);
    gb.op_batch_gemm("Mc_pv", pm, vg, ao_part, false, false);
    let ao = gb.add_intermediate("Mc_ao", SynDataType::Float, &[dh, gq * t, nkv]);
    gb.add_node(
        "gaudium_qsa_sp_out",
        "Mc_qsa_out",
        &[ao_part, stats, cursor],
        &[ao],
        &u32_params(&[t as u32, 0u32, 0u32]),
    );
    let core = gb.add_intermediate("Mc_core", SynDataType::Bf16, &[nh * dh, t]);
    gb.add_node("gaudium_attn_post_f32", "Mc_attn_post", &[ao, prep.qg], &[core], &[]);

    // 2. Pick only the accepted row `a_out` before `M_W_o`, MoE, final HC mixer, and LM head
    let inj_attn = inj_attn.expect("attn HC combine");
    let (r_a, inj_a, core_a) = if t > 1 {
        let ra = gb.add_intermediate("Mc_r_a", SynDataType::Bf16, &[rw, 1]);
        gb.op_gather_bf16("Mc_r_pick", r_mtp_in, a_out, ra, 1);
        let ia = gb.add_intermediate("Mc_inj_a", SynDataType::Bf16, &[hc, 1]);
        gb.op_gather_bf16("Mc_inj_pick", inj_attn, a_out, ia, 1);
        let ca = gb.add_intermediate("Mc_core_a", SynDataType::Bf16, &[nh * dh, 1]);
        gb.op_gather_bf16("Mc_core_pick", core, a_out, ca, 1);
        (ra, ia, ca)
    } else {
        (r_mtp_in, inj_attn, core)
    };

    let (r1, f_xn) = append_q4_mtp_layer_tail_t1(gb, spec, r_a, inj_a, core_a, "Mc_");
    let d1 = append_q4_mtp_readout_with(gb, spec, r1, f_xn, "Mc_F_", nvd, dv_head, dv_ids);
    (r1, d1, prep.kcache, prep.vcache, prep.ibcache)
}

/// Monolithic speculative verify + native MTP catch-up + recursive draft step (`T = k + 1`
/// verify rows, `kd` drafted tokens for the next step, `ns` checkpoint slots) in ONE `synLaunch`.
#[allow(clippy::too_many_arguments)]
pub fn build_q4_spec_mtp_step_graph_with(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    t: u64,
    kd: u64,
    ns: u64,
    nvd: u64,
    gdn_fast: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let fp8_tag = if spec.fp8_weights { "_fp8" } else { "" };
    let mut gb = GraphBuilder::new(format!("g_q4_spec_mtp_T{t}_D{kd}_V{nvd}_C{nch}{fp8_tag}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }

    let tr = append_q4_spec_trunk_verify(&mut gb, spec, lmax, nch, t, ns, gdn_fast);
    let r_last = *tr.layer_out.last().expect("at least one trunk layer");
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);

    let (r1, d1, kcache, vcache, ibcache) = append_q4_mtp_catchup_d1(
        &mut gb,
        spec,
        r_last,
        tr.tokens,
        tr.cursor,
        tr.a_out,
        t,
        nch,
        lmax,
        nvd,
        "mtp_W_lmd",
        "mtp_dv_ids",
    );

    // 3. Recursive fresh-window QSA drafts `d = 2..=kd`
    let drafts = append_q4_mtp_rec_chain(
        &mut gb,
        spec,
        r1,
        d1,
        tr.cursor_out,
        tr.cursor_out,
        kd,
        kcache,
        vcache,
        ibcache,
        rope_c,
        rope_s,
        nch,
        lmax,
        nvd,
    );

    // 4. Assemble `next_ids {kd + 1} = [tokens[a_out], d1, ..., d_{kd}]`
    let first_tok = gb.add_intermediate("mtp_next0", SynDataType::Int32, &[1]);
    gb.add_node("gaudium_sel", "mtp_next0_sel", &[tr.tokens, tr.a_out], &[first_tok], &[]);
    let mut all_ids = Vec::with_capacity(kd as usize + 1);
    all_ids.push(first_tok);
    all_ids.extend(drafts);
    let next = gb.add_persistent_tensor("next_ids", SynDataType::Int32, &[kd + 1]);
    gb.op_concat("mtp_next_ids", &all_ids, next, 0);

    gb
}
