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
    append_q4_qsa_core_at, append_q4_qsa_core_pre_wo, append_q4_spec_trunk_verify_slots,
    hc_comb_norm_ok, hc_width, q4_active_ctx, q4_widths_tag, Q4SpecSlotOut,
};
use super::packer::{is_q4_weight_or_table, Qwen4Packer};
use crate::core::qwen4::{
    q4_mtp_slack_rows_checked, qsa_qb_rows, qsa_span_cols, validate_q4_mtp_draft_vocab,
    validate_q4_mtp_drafts, validate_q4_mtp_layers,
};
use crate::engine::fp8_pack::ExtPacker;
use crate::engine::moe::{append_moe_sublayer, MOE_GROUP_ROWS};
use crate::engine::packer::WeightPacker;
use crate::engine::shared::drafts::dspine::{cat_slot_cols, packed_rows, split_slot_cols};
use crate::engine::shared::drafts::draft_vocab::draft_vocab_ids;
use crate::engine::shared::wave_graph::add_linear_bf16_interm;
use crate::engine::shared::kv::KV_CHUNK;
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
        mtp_spec.fp8_moe_experts = false;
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
/// `b = 1` row, returning the predicted token id as `Int32 {1}`.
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
    append_q4_mtp_readout_slots(gb, spec, r_out, pre_xn, apfx, 1, nvd, dv_head, dv_ids)[0]
}

/// Appends the MTP final hyper-connection mixer, LM head (or draft vocabulary), and argmax over
/// `b >= 1` rows (`r_out {RW, b}`), returning one `Int32 {1}` token id per row.
#[allow(clippy::too_many_arguments)]
fn append_q4_mtp_readout_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    r_out: TensorId,
    pre_xn: Option<TensorId>,
    apfx: &str,
    b: u64,
    nvd: u64,
    dv_head: &str,
    dv_ids: &str,
) -> Vec<TensorId> {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;

    let (h_final, _) = match pre_xn {
        Some(xn) => append_hc_read_from_xn(gb, xn, "mtp_F_hc_", apfx, hid, hc, lr, false, b),
        None => append_hc_read(gb, r_out, "mtp_F_hc_", apfx, hid, hc, lr, false, b),
    };
    let logits = if nvd > 0 {
        add_linear_bf16_interm(
            gb,
            h_final,
            dv_head,
            hid,
            nvd,
            b,
            &format!("{apfx}logits"),
        )
    } else {
        crate::engine::lm_head::add_lm_head(
            gb,
            spec,
            h_final,
            b,
            &format!("{apfx}logits"),
            false,
        )
    };
    let li = gb.add_intermediate(format!("{apfx}tok_li"), SynDataType::Int32, &[1, b]);
    gb.op_argmax_bf16(format!("{apfx}argmax"), logits, li, 0);
    let toks_1b = if nvd == 0 {
        li
    } else {
        let flat = gb.add_intermediate(format!("{apfx}tok_flat"), SynDataType::Int32, &[b]);
        gb.op_reshape(format!("{apfx}tok_rs"), li, flat);
        let tab = gb.get_or_add_persistent_tensor(dv_ids, SynDataType::Int32, &[1, nvd]);
        let o2 = gb.add_intermediate(format!("{apfx}dv_o2"), SynDataType::Int32, &[1, b]);
        gb.add_node(
            "gather_fwd_i32",
            format!("{apfx}dvmap"),
            &[tab, flat],
            &[o2],
            as_param_bytes(&GatherParams { axis: 1 }),
        );
        o2
    };
    if b == 1 {
        let tok = gb.add_intermediate(format!("{apfx}tok"), SynDataType::Int32, &[1]);
        gb.op_reshape(format!("{apfx}dv_rs"), toks_1b, tok);
        vec![tok]
    } else {
        let widths = vec![1u64; b as usize];
        let cols = split_slot_cols(
            gb,
            toks_1b,
            SynDataType::Int32,
            1,
            &widths,
            &format!("{apfx}tok_sp"),
            |j| format!("{apfx}s{j}_tok_col"),
        );
        cols.into_iter()
            .enumerate()
            .map(|(j, col)| {
                let tok = gb.add_intermediate(format!("{apfx}s{j}_tok"), SynDataType::Int32, &[1]);
                gb.op_reshape(format!("{apfx}s{j}_tok_rs"), col, tok);
                tok
            })
            .collect()
    }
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

/// Appends the MTP per-slot QSA cache prep (`gaudium_attn_prep` + `gaudium_qsa_prep`) from already
/// projected `(qg, k, v, iqk)` tensors, sizing `M_ikcache` / `M_ibcache` to `q4_active_ctx(nch, lmax)`.
#[allow(clippy::too_many_arguments)]
fn append_q4_mtp_qsa_prep_projected(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    qg: TensorId,
    k: TensorId,
    v: TensorId,
    iqk: TensorId,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    cache_pfx: &str,
    spfx: &str,
    t: u64,
    nch: u64,
    lmax: u64,
) -> MtpQsaPrep {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = crate::core::qwen4::attn_group(nh, nkv);
    let id = q4.indexer_head_dim;
    let act_ctx = q4_active_ctx(nch, lmax);
    let nb = crate::core::qwen4::qsa_partition(act_ctx, q4.indexer_compress_ratio).0;
    let cache_b = nkv * nch;

    let qn_w = gb.get_or_add_persistent_tensor("M_qn_w", SynDataType::Float, &[dh]);
    let kn_w = gb.get_or_add_persistent_tensor("M_kn_w", SynDataType::Float, &[dh]);
    let qb_rows = qsa_qb_rows(gq, t);
    let qb = gb.add_intermediate(format!("{spfx}qb"), SynDataType::Bf16, &[dh, qb_rows, nkv]);
    let kcache = gb.add_persistent_tensor(
        format!("{cache_pfx}M_kcache"),
        SynDataType::Bf16,
        &[dh, KV_CHUNK, cache_b],
    );
    let vcache = gb.add_persistent_tensor(
        format!("{cache_pfx}M_vcache"),
        SynDataType::Bf16,
        &[dh, KV_CHUNK, cache_b],
    );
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
        &[id, qsa_span_cols(q4.indexer_n_heads, t)],
    );
    let ikcache = gb.add_persistent_tensor(
        format!("{cache_pfx}M_ikcache"),
        SynDataType::Bf16,
        &[id, act_ctx],
    );
    let ibcache = gb.add_persistent_tensor(
        format!("{cache_pfx}M_ibcache"),
        SynDataType::Bf16,
        &[id, nb],
    );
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

/// Appends the MTP attention projections (`W_qg`, `W_k`, `W_v`, `W_iqk`), `gaudium_attn_prep`,
/// and `gaudium_qsa_prep` over `t` rows at `cursor` (single-slot caches).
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
    let iqk_dim = crate::core::qwen4::qsa_proj_dim(
        q4.indexer_n_heads,
        q4.indexer_kv_heads,
        q4.indexer_head_dim,
    )
    .expect("QSA indexer dims are checked at load");

    let qg = add_linear_bf16_interm(gb, x, "M_W_qg", hid, spec.qg_dim(), t, &format!("{spfx}qg"));
    let k = add_linear_bf16_interm(gb, x, "M_W_k", hid, spec.kv_dim(), t, &format!("{spfx}k"));
    let v = add_linear_bf16_interm(gb, x, "M_W_v", hid, spec.kv_dim(), t, &format!("{spfx}v"));
    let iqk = add_linear_bf16_interm(gb, x, "M_W_iqk", hid, iqk_dim, t, &format!("{spfx}iqk"));

    append_q4_mtp_qsa_prep_projected(
        gb, spec, qg, k, v, iqk, cursor, rope_c, rope_s, "", spfx, t, nch, lmax,
    )
}

/// Finishes `M_W_o` + HC write + `M_mhc` + MoE + HC write (fusing with `mtp_F_hc_norm_w`) on
/// `b >= 1` rows, returning `(r_mtp_out {RW, b}, opt_next_xn)`.
#[allow(clippy::too_many_arguments)]
fn append_q4_mtp_layer_tail(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    r_in: TensorId,
    inj_attn: TensorId,
    core: TensorId,
    apfx: &str,
    b: u64,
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
        b,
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
            b,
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
            b,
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
            b,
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
            b,
        ),
    };
    let mlp_out = append_moe_sublayer(gb, spec, x_mlp, "M_", apfx, b, true, MOE_GROUP_ROWS, true);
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
            b,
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
            b,
        );
        (r_out, None)
    }
}

/// Outputs of the fresh-window QSA attention pass for one MTP draft slot (`t = 1`).
struct RecQsaSlotOut {
    core: TensorId,
    kf: TensorId,
    vf: TensorId,
    ikf: TensorId,
}

/// Runs one slot's fresh-window QSA attention pass (`t = 1`) from prepped projections `(qg, k, v,
/// iqk)` against committed history `< big_cursor` in `(kcache, vcache, ibcache)` and earlier
/// fresh drafts `(kf_in, vf_in, ikf_in)` at `slot`, returning `core {nh*dh, 1}` + updated
/// fresh windows `(kf, vf, ikf)`.
#[allow(clippy::too_many_arguments)]
fn append_q4_mtp_rec_qsa_slot(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    qg: TensorId,
    k: TensorId,
    v: TensorId,
    iqk: TensorId,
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
) -> RecQsaSlotOut {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = crate::core::qwen4::attn_group(nh, nkv);
    let id = q4.indexer_head_dim;
    let nblk = crate::core::qwen4::qsa_partition(q4.indexer_budget, q4.indexer_compress_ratio).0;
    let act_ctx = q4_active_ctx(nch, lmax);
    let nb = crate::core::qwen4::qsa_partition(act_ctx, q4.indexer_compress_ratio).0;
    let nw = act_ctx.div_ceil(2048);
    let nf = Q4_MTP_FRESH_SLOTS;
    let cache_b = nkv * nch;

    let zero = gb.get_or_add_persistent_tensor("mtp_zero", SynDataType::Int32, &[1]);
    let fpos = gb.get_or_add_persistent_tensor("mtp_fpos", SynDataType::Int32, &[nf]);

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

    // 5. Combine big-cache and fresh-window partials + output gate -> core {NH*DH, 1}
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
    RecQsaSlotOut { core, kf, vf, ikf }
}

/// Runs `kd - 1` recursive drafts for `b = 1` starting from `(r1, d1)` at `pos_cursor` / `big_cursor`.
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
    let mut per_slot = append_q4_mtp_rec_chain_slots(
        gb,
        spec,
        r1,
        &[d1],
        &[String::new()],
        &[pos_cursor],
        &[big_cursor],
        kd,
        &[(kcache, vcache, ibcache)],
        rope_c,
        rope_s,
        nch,
        lmax,
        nvd,
    );
    per_slot.pop().expect("single slot drafts")
}

/// Batched `kd - 1` recursive MTP draft passes across `b >= 1` slots: shares `embed_table`,
/// `mtp_W_fc_*`, `M_ahc`, `M_W_qg/k/v/iqk`, `M_W_o`, `M_` routed MoE, `mtp_F_hc`, and LM head
/// once per draft step across all `b` rows while keeping per-slot fresh QSA windows and `M_*cache`.
/// Returns `drafts[j] = [d1_j, ..., d_{kd}_j]`.
#[allow(clippy::too_many_arguments)]
fn append_q4_mtp_rec_chain_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    r1_all: TensorId,
    d1s: &[TensorId],
    pfxs: &[String],
    pos_cursors: &[TensorId],
    big_cursors: &[TensorId],
    kd: u64,
    caches: &[(TensorId, TensorId, TensorId)],
    rope_c: TensorId,
    rope_s: TensorId,
    nch: u64,
    lmax: u64,
    nvd: u64,
) -> Vec<Vec<TensorId>> {
    let b = d1s.len() as u64;
    let mut drafts: Vec<Vec<TensorId>> = d1s.iter().map(|&d1| vec![d1]).collect();
    if kd < 2 {
        return drafts;
    }
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let nh = spec.n_heads;
    let dh = spec.head_dim;
    let id = q4.indexer_head_dim;
    let iqk_dim = crate::core::qwen4::qsa_proj_dim(q4.indexer_n_heads, q4.indexer_kv_heads, id)
        .expect("QSA indexer dims are checked at load");
    let nf = Q4_MTP_FRESH_SLOTS;

    let fz_k = gb.get_or_add_persistent_tensor(
        "mtp_fz_k",
        SynDataType::Bf16,
        &[spec.head_dim, nf, spec.n_kv_heads],
    );
    let fz_v = gb.get_or_add_persistent_tensor(
        "mtp_fz_v",
        SynDataType::Bf16,
        &[spec.head_dim, nf, spec.n_kv_heads],
    );
    let fz_ik = gb.get_or_add_persistent_tensor("mtp_fz_ik", SynDataType::Bf16, &[id, nf]);
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);

    let mut fresh: Vec<(TensorId, TensorId, TensorId)> = vec![(fz_k, fz_v, fz_ik); b as usize];
    let mut prev_r = r1_all;
    let mut prev_toks: Vec<TensorId> = d1s.to_vec();
    let widths = vec![1u64; b as usize];

    for d in 2..=kd {
        let off = (d - 2) as u32;
        let dpfx = format!("Md{d}_");
        let prev_tok_ids = if b == 1 {
            prev_toks[0]
        } else {
            let cat = gb.add_intermediate(format!("{dpfx}prev_toks"), SynDataType::Int32, &[b]);
            gb.op_concat(format!("{dpfx}ptok_cat"), &prev_toks, cat, 0);
            cat
        };
        let e = gb.add_intermediate(format!("{dpfx}e"), SynDataType::Bf16, &[hid, b]);
        gb.op_gather_bf16(format!("{dpfx}embed"), table, prev_tok_ids, e, 1);
        let r_in = append_q4_mtp_fuse(gb, spec, e, prev_r, &dpfx, b);
        let (x_attn, inj_attn) =
            append_hc_read(gb, r_in, "M_ahc_", &format!("{dpfx}ahc_"), hid, hc, lr, true, b);

        let qg = add_linear_bf16_interm(gb, x_attn, "M_W_qg", hid, spec.qg_dim(), b, &format!("{dpfx}qg"));
        let k = add_linear_bf16_interm(gb, x_attn, "M_W_k", hid, spec.kv_dim(), b, &format!("{dpfx}k"));
        let v = add_linear_bf16_interm(gb, x_attn, "M_W_v", hid, spec.kv_dim(), b, &format!("{dpfx}v"));
        let iqk = add_linear_bf16_interm(gb, x_attn, "M_W_iqk", hid, iqk_dim, b, &format!("{dpfx}iqk"));

        let (qgs, ks, vs, iqks) = if b == 1 {
            (vec![qg], vec![k], vec![v], vec![iqk])
        } else {
            (
                split_slot_cols(gb, qg, SynDataType::Bf16, spec.qg_dim(), &widths, &format!("{dpfx}qg"), |j| format!("{}{dpfx}qg", pfxs[j])),
                split_slot_cols(gb, k, SynDataType::Bf16, spec.kv_dim(), &widths, &format!("{dpfx}k"), |j| format!("{}{dpfx}k", pfxs[j])),
                split_slot_cols(gb, v, SynDataType::Bf16, spec.kv_dim(), &widths, &format!("{dpfx}v"), |j| format!("{}{dpfx}v", pfxs[j])),
                split_slot_cols(gb, iqk, SynDataType::Bf16, iqk_dim, &widths, &format!("{dpfx}iqk"), |j| format!("{}{dpfx}iqk", pfxs[j])),
            )
        };

        let mut cores = Vec::with_capacity(b as usize);
        for j in 0..b as usize {
            let sp = format!("{}{dpfx}", pfxs[j]);
            let (kf_in, vf_in, ikf_in) = fresh[j];
            let (kc, vc, ibc) = caches[j];
            let out = append_q4_mtp_rec_qsa_slot(
                gb,
                spec,
                qgs[j],
                ks[j],
                vs[j],
                iqks[j],
                kf_in,
                vf_in,
                ikf_in,
                pos_cursors[j],
                big_cursors[j],
                off,
                off,
                &sp,
                kc,
                vc,
                ibc,
                rope_c,
                rope_s,
                nch,
                lmax,
            );
            fresh[j] = (out.kf, out.vf, out.ikf);
            cores.push(out.core);
        }

        let core_all = if b == 1 {
            cores[0]
        } else {
            cat_slot_cols(
                gb,
                &cores,
                SynDataType::Bf16,
                &[nh * dh, b],
                1,
                &format!("{dpfx}core_cat"),
            )
        };
        let (r_out, f_xn) = append_q4_mtp_layer_tail(
            gb,
            spec,
            r_in,
            inj_attn.expect("attn HC combine"),
            core_all,
            &dpfx,
            b,
        );
        let toks = append_q4_mtp_readout_slots(
            gb,
            spec,
            r_out,
            f_xn,
            &format!("{dpfx}F_"),
            b,
            nvd,
            "mtp_W_lmd",
            "mtp_dv_ids",
        );
        for j in 0..b as usize {
            drafts[j].push(toks[j]);
        }
        prev_r = r_out;
        prev_toks = toks;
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
    let lm_tag = if nvd == 0 {
        super::graphs::q4_lm_head_tag(spec.lm_head)
    } else {
        ""
    };
    let mut gb = GraphBuilder::new(format!("g_q4_mtp_first_K{kd}_V{nvd}{tag}_C{nch}{lm_tag}"));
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
        nch,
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

/// Multi-slot MTP catch-up (`r_last {RW, total_rows}` across `slots`): writes per-slot
/// `M_kcache/vcache/ikcache/ibcache` and computes QSA `core_j`, picks each slot's accepted row
/// `a_out`, then batches `M_W_o`, `M_` routed MoE, `mtp_F_hc`, and readout once across `b` rows.
/// Returns `(r1_all {RW, b}, d1s, per_slot_caches)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn append_q4_mtp_catchup_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    r_last: TensorId,
    slots: &[Q4SpecSlotOut],
    nch: u64,
    lmax: u64,
    nvd: u64,
    dv_head: &str,
    dv_ids: &str,
) -> (TensorId, Vec<TensorId>, Vec<(TensorId, TensorId, TensorId)>) {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let rw = hc_width(hc, hid);
    let nh = spec.n_heads;
    let dh = spec.head_dim;
    let iqk_dim = crate::core::qwen4::qsa_proj_dim(
        q4.indexer_n_heads,
        q4.indexer_kv_heads,
        q4.indexer_head_dim,
    )
    .expect("QSA indexer dims are checked at load");
    let widths: Vec<u64> = slots.iter().map(|s| s.t).collect();
    let total_rows = packed_rows(&widths);
    let b = slots.len() as u64;

    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    let zero = gb.get_or_add_persistent_tensor("mtp_zero", SynDataType::Int32, &[1]);

    // 1. Gather next tokens across all verified rows of every slot, fuse with `r_last`, read HC
    let c_ids_all = if b == 1 {
        let sl = &slots[0];
        let c_ids = gb.add_intermediate("mtp_c_ids", SynDataType::Int32, &[sl.t]);
        gb.add_node("gaudium_sel", "mtp_c_ids_sel", &[sl.tokens, zero], &[c_ids], &[]);
        c_ids
    } else {
        let parts: Vec<TensorId> = slots
            .iter()
            .map(|sl| {
                let c_ids =
                    gb.add_intermediate(format!("{}mtp_c_ids", sl.pfx), SynDataType::Int32, &[sl.t]);
                gb.add_node(
                    "gaudium_sel",
                    format!("{}mtp_c_ids_sel", sl.pfx),
                    &[sl.tokens, zero],
                    &[c_ids],
                    &[],
                );
                c_ids
            })
            .collect();
        let cat = gb.add_intermediate("mtp_c_ids_all", SynDataType::Int32, &[total_rows]);
        gb.op_concat("mtp_c_ids_cat", &parts, cat, 0);
        cat
    };
    let e_all = gb.add_intermediate("Mc_e", SynDataType::Bf16, &[hid, total_rows]);
    gb.op_gather_bf16("Mc_embed", table, c_ids_all, e_all, 1);
    let r_mtp_in_all = append_q4_mtp_fuse(gb, spec, e_all, r_last, "Mc_", total_rows);
    let (x_attn_all, inj_attn_all) =
        append_hc_read(gb, r_mtp_in_all, "M_ahc_", "Mc_ahc_", hid, hc, lr, true, total_rows);
    let inj_attn_all = inj_attn_all.expect("attn HC combine");

    // 2. Project Q/K/V/IQK once across all `total_rows`, then prep & run QSA core per slot
    let qg_all =
        add_linear_bf16_interm(gb, x_attn_all, "M_W_qg", hid, spec.qg_dim(), total_rows, "Mc_qg");
    let k_all =
        add_linear_bf16_interm(gb, x_attn_all, "M_W_k", hid, spec.kv_dim(), total_rows, "Mc_k");
    let v_all =
        add_linear_bf16_interm(gb, x_attn_all, "M_W_v", hid, spec.kv_dim(), total_rows, "Mc_v");
    let iqk_all =
        add_linear_bf16_interm(gb, x_attn_all, "M_W_iqk", hid, iqk_dim, total_rows, "Mc_iqk");

    let (qgs, ks, vs, iqks, r_ins, injs) = if b == 1 {
        (
            vec![qg_all],
            vec![k_all],
            vec![v_all],
            vec![iqk_all],
            vec![r_mtp_in_all],
            vec![inj_attn_all],
        )
    } else {
        (
            split_slot_cols(gb, qg_all, SynDataType::Bf16, spec.qg_dim(), &widths, "Mc_qg", |j| format!("{}Mc_qg", slots[j].pfx)),
            split_slot_cols(gb, k_all, SynDataType::Bf16, spec.kv_dim(), &widths, "Mc_k", |j| format!("{}Mc_k", slots[j].pfx)),
            split_slot_cols(gb, v_all, SynDataType::Bf16, spec.kv_dim(), &widths, "Mc_v", |j| format!("{}Mc_v", slots[j].pfx)),
            split_slot_cols(gb, iqk_all, SynDataType::Bf16, iqk_dim, &widths, "Mc_iqk", |j| format!("{}Mc_iqk", slots[j].pfx)),
            split_slot_cols(gb, r_mtp_in_all, SynDataType::Bf16, rw, &widths, "Mc_rin", |j| format!("{}Mc_rin", slots[j].pfx)),
            split_slot_cols(gb, inj_attn_all, SynDataType::Bf16, hc, &widths, "Mc_inj", |j| format!("{}Mc_inj", slots[j].pfx)),
        )
    };

    let mut caches = Vec::with_capacity(slots.len());
    let mut r_as = Vec::with_capacity(slots.len());
    let mut inj_as = Vec::with_capacity(slots.len());
    let mut core_as = Vec::with_capacity(slots.len());
    for (j, sl) in slots.iter().enumerate() {
        let ssp = format!("{}Mc_", sl.pfx);
        let prep = append_q4_mtp_qsa_prep_projected(
            gb,
            spec,
            qgs[j],
            ks[j],
            vs[j],
            iqks[j],
            sl.cursor,
            rope_c,
            rope_s,
            &sl.pfx,
            &ssp,
            sl.t,
            nch,
            lmax,
        );
        let core = append_q4_qsa_core_pre_wo(
            gb,
            spec,
            prep.qb,
            prep.qi,
            prep.qg,
            prep.kcache,
            prep.vcache,
            prep.ibcache,
            sl.cursor,
            0,
            &ssp,
            sl.t,
            nch,
            lmax,
        );
        let (ra, ia, ca) = if sl.t > 1 {
            let ra = gb.add_intermediate(format!("{ssp}r_a"), SynDataType::Bf16, &[rw, 1]);
            gb.op_gather_bf16(format!("{ssp}r_pick"), r_ins[j], sl.a_out, ra, 1);
            let ia = gb.add_intermediate(format!("{ssp}inj_a"), SynDataType::Bf16, &[hc, 1]);
            gb.op_gather_bf16(format!("{ssp}inj_pick"), injs[j], sl.a_out, ia, 1);
            let ca = gb.add_intermediate(format!("{ssp}core_a"), SynDataType::Bf16, &[nh * dh, 1]);
            gb.op_gather_bf16(format!("{ssp}core_pick"), core, sl.a_out, ca, 1);
            (ra, ia, ca)
        } else {
            (r_ins[j], injs[j], core)
        };
        caches.push((prep.kcache, prep.vcache, prep.ibcache));
        r_as.push(ra);
        inj_as.push(ia);
        core_as.push(ca);
    }

    // 3. Batch accepted rows across all slots through M_W_o, M_ MoE, mtp_F_hc, and readout
    let (r_b, inj_b, core_b) = if b == 1 {
        (r_as[0], inj_as[0], core_as[0])
    } else {
        (
            cat_slot_cols(gb, &r_as, SynDataType::Bf16, &[rw, b], 1, "Mc_r_b"),
            cat_slot_cols(gb, &inj_as, SynDataType::Bf16, &[hc, b], 1, "Mc_inj_b"),
            cat_slot_cols(gb, &core_as, SynDataType::Bf16, &[nh * dh, b], 1, "Mc_core_b"),
        )
    };
    let (r1_all, f_xn) = append_q4_mtp_layer_tail(gb, spec, r_b, inj_b, core_b, "Mc_", b);
    let d1s = append_q4_mtp_readout_slots(gb, spec, r1_all, f_xn, "Mc_F_", b, nvd, dv_head, dv_ids);
    (r1_all, d1s, caches)
}

/// Canonical recipe name for a solo or batched native MTP speculative verify + draft step.
pub fn q4_spec_mtp_step_name(
    widths: &[u64],
    nch: u64,
    kd: u64,
    nvd: u64,
    replay: bool,
    fp8: bool,
) -> String {
    q4_spec_mtp_step_name_mode(widths, nch, kd, nvd, replay, fp8, false)
}

/// [`q4_spec_mtp_step_name`] with optional Wave MME suffix (`_mmew`).
pub fn q4_spec_mtp_step_name_mode(
    widths: &[u64],
    nch: u64,
    kd: u64,
    nvd: u64,
    replay: bool,
    fp8: bool,
    mme_wave: bool,
) -> String {
    q4_spec_mtp_step_name_prec(
        widths,
        nch,
        kd,
        nvd,
        replay,
        fp8,
        fp8,
        crate::engine::lm_head::LmHeadPrecision::Bf16,
        mme_wave,
    )
}

/// Canonical recipe name for a solo or batched native MTP speculative verify + draft step across
/// full precision, hybrid routed-MoE precision, readout precision, and Wave MME lowering.
#[allow(clippy::too_many_arguments)]
pub fn q4_spec_mtp_step_name_prec(
    widths: &[u64],
    nch: u64,
    kd: u64,
    nvd: u64,
    replay: bool,
    fp8_weights: bool,
    fp8_moe_experts: bool,
    lm_head: crate::engine::lm_head::LmHeadPrecision,
    mme_wave: bool,
) -> String {
    let rp = if replay { "r" } else { "" };
    let wtag = q4_widths_tag(widths);
    let prec_tag = super::graphs::q4_prec_tag(fp8_weights, fp8_moe_experts);
    let lm_tag = super::graphs::q4_lm_head_tag(lm_head);
    let wave_tag = if mme_wave { "_mmew" } else { "" };
    format!("g_q4_spec_mtp{rp}_{wtag}_D{kd}_V{nvd}_C{nch}{prec_tag}{lm_tag}{wave_tag}")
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
    build_q4_spec_mtp_step_graph_slots(
        spec,
        lmax,
        nch,
        &[t],
        kd,
        ns,
        nvd,
        gdn_fast,
        false,
        elf_hashes,
    )
}

/// Multi-slot (and optional GDN-replay) native MTP speculative verify + batched catch-up +
/// batched recursive fresh-window QSA drafting step across `widths`.
#[allow(clippy::too_many_arguments)]
pub fn build_q4_spec_mtp_step_graph_slots(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    widths: &[u64],
    kd: u64,
    ns: u64,
    nvd: u64,
    gdn_fast: bool,
    replay: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_q4_spec_mtp_step_graph_slots_mode(
        spec, lmax, nch, widths, kd, ns, nvd, gdn_fast, replay, false, elf_hashes,
    )
}

/// [`build_q4_spec_mtp_step_graph_slots`] with optional Wave MME routed-MoE lowering (`mme_wave`).
#[allow(clippy::too_many_arguments)]
pub fn build_q4_spec_mtp_step_graph_slots_mode(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    widths: &[u64],
    kd: u64,
    ns: u64,
    nvd: u64,
    gdn_fast: bool,
    replay: bool,
    mme_wave: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let mut gb = GraphBuilder::new(q4_spec_mtp_step_name_prec(
        widths,
        nch,
        kd,
        nvd,
        replay,
        spec.fp8_weights,
        spec.fp8_moe_experts,
        spec.lm_head,
        mme_wave,
    ));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }

    let tr = append_q4_spec_trunk_verify_slots(
        &mut gb, spec, lmax, nch, widths, ns, gdn_fast, replay, mme_wave,
    );
    let r_last = *tr.layer_out.last().expect("at least one trunk layer");
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);

    let (r1_all, d1s, caches) = append_q4_mtp_catchup_slots(
        &mut gb,
        spec,
        r_last,
        &tr.slots,
        nch,
        lmax,
        nvd,
        "mtp_W_lmd",
        "mtp_dv_ids",
    );

    // 3. Recursive fresh-window QSA drafts `d = 2..=kd` batched across all slots
    let pfxs: Vec<String> = tr.slots.iter().map(|s| s.pfx.clone()).collect();
    let cur_outs: Vec<TensorId> = tr.slots.iter().map(|s| s.cursor_out).collect();
    let per_slot_drafts = append_q4_mtp_rec_chain_slots(
        &mut gb,
        spec,
        r1_all,
        &d1s,
        &pfxs,
        &cur_outs,
        &cur_outs,
        kd,
        &caches,
        rope_c,
        rope_s,
        nch,
        lmax,
        nvd,
    );

    // 4. Assemble `[s{j}_]next_ids {kd + 1} = [tokens[a_out], d1, ..., d_{kd}]` per slot
    for (sl, slot_drafts) in tr.slots.iter().zip(per_slot_drafts) {
        let sp = &sl.pfx;
        let first_tok = gb.add_intermediate(format!("{sp}mtp_next0"), SynDataType::Int32, &[1]);
        gb.add_node(
            "gaudium_sel",
            format!("{sp}mtp_next0_sel"),
            &[sl.tokens, sl.a_out],
            &[first_tok],
            &[],
        );
        let mut all_ids = Vec::with_capacity(kd as usize + 1);
        all_ids.push(first_tok);
        all_ids.extend(slot_drafts);
        let next = gb.add_persistent_tensor(format!("{sp}next_ids"), SynDataType::Int32, &[kd + 1]);
        gb.op_concat(format!("{sp}mtp_next_ids"), &all_ids, next, 0);
    }

    gb
}
