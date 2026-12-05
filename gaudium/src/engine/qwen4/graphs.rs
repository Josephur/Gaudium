//! Synapse graph builders for the Qwen4-MoE engine on Intel Gaudi 2.
//!
//! Covers all Qwen4-specific architectural blocks using Gaudi 2 native TPC kernels and MME GEMMs:
//! - **Hyper-Connections (HC)**: 4-stream widened residual `[S * H, T]` with grouped zero-centered
//!   RMSNorm (`gaudium_hc_norm`), low-rank SiLU read-out (`gaudium_hc_mix`, `1/S` folded into
//!   `W_hc_dn`), and broadcast write-back (`gaudium_hc_combine`, `1/S` folded into `W_hc_inj`).
//! - **Per-Layer Embeddings (PLE)**: host-gathered n-gram embeddings uploaded to `ple_emb`, gated
//!   against the residual (`gaudium_ple_gate`), and convolved with a dilated-3 depthwise conv
//!   (`gaudium_ple_conv`, rolling 9-row state with per-row checkpoints for speculative rollback).
//! - **Gated DeltaNet (GDN)**: `k16r2` recurrence with `k16r2s` sigmoid output gate (`flags |= 1 << 10`).
//! - **Qwen Sparse Attention (QSA)**: unified gathered sparse core (`gaudium_attn_prep` compact-Q
//!   + `gaudium_qsa_prep` + MME indexer dot + `gaudium_qsa_score` + `gaudium_qsa_select` `-DBITMAP`
//!   + `gaudium_qsa_gather` + MME QK/PV + `gaudium_qsa_sp_softmax` + `gaudium_qsa_sp_out`
//!   + `gaudium_attn_post_f32`), handling both dense (`<= budget`) and sparse (`> budget`) rows
//!   in one graph with O(1) gather width `q4_qsa_gather_slots(nblk)`.
//! - **MoE**: reuses `engine::moe::append_moe_sublayer` (routed `moe_bf16` or dense-masked).
//! - **DFlash2**: captures 4-stream mean taps after `dc.taps` layers and appends
//!   `dflash2::append_step_drafter` onto the monolithic verify step graph.

use crate::core::qwen4::{qsa_gather_slots_checked, validate_q4_hc, validate_q4_ple_layer_id};
use crate::engine::moe::{append_moe_sublayer_with, MOE_GROUP_ROWS};
use crate::engine::qwen3::spec::dflash2::{self, DFlash2Cfg};
use crate::engine::qwen3::{add_linear_bf16, add_linear_bf16_interm, KV_CHUNK};
use crate::model_spec::ModelSpec;
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, TensorId};
use crate::synapse::ops::u32_params;

/// Tokens per QSA index block the QSA kernels are built for (`gaudium_qsa_prep`,
/// `gaudium_qsa_gather` and `gaudium_qsa_select` group 4 cache rows per block).
pub const QSA_KERNEL_GROUP: u64 = 4;
/// Index blocks `gaudium_qsa_select` can rank in one row: its block keys are 16-bit
/// (`nb - 32768 - b` must stay above the -32768 that marks a block out of the tie).
pub const QSA_SELECT_MAX_BLOCKS: u64 = 65_535;
/// Taps of the PLE conv `gaudium_ple_conv` is built for (`out[t] = sum_k w[k] x[t - (3 - k) * d]`).
pub const PLE_CONV_TAPS: u64 = 4;
/// Dilation of the PLE conv `gaudium_ple_conv` is built for (its taps read `t - 9`, `t - 6`, `t - 3`, `t`).
pub const PLE_CONV_DILATION: u64 = 3;
/// RMSNorm epsilon `gaudium_hc_norm` and `gaudium_hc_comb_norm` are built with.
pub const HC_NORM_EPS: f64 = 1e-6;
/// Chunk width (rows) of the MME GDN prefill recurrence.
pub const Q4_GDN_CHUNK: u64 = crate::engine::qwen3::prefill::GDN_CHUNK;
/// Maximum active KV chunks (× 4096 tokens = 16,384) handled by chunked masked QSA prefill
/// before falling back to gathered sparse QSA.
pub const Q4_QSA_CHUNKED_MAX_CHUNKS: u64 = 4;
/// Maximum tile width for the gathered-QSA prefill fallback past `Q4_QSA_CHUNKED_MAX_CHUNKS`.
pub const Q4_QSA_GATHER_TILE: u64 = 64;

/// History rows of the PLE conv state for the kernel's geometry (`verified::q4_ple_conv_state_len`).
pub fn ple_state_rows() -> u64 {
    crate::verified::q4_ple_conv_state_len(PLE_CONV_TAPS, PLE_CONV_DILATION)
        .expect("the PLE kernel's state length fits in u64")
}

/// Base TPC kernel ELFs required by every Qwen4-MoE graph.
pub const QWEN4_BASE_ELFS: &[&str] = &[
    // Hyper-Connections
    "GAUDIUM_HCNORM_ELF",
    "GAUDIUM_HCMIX_ELF",
    "GAUDIUM_HCCOMB_ELF",
    // PLE
    "GAUDIUM_PLEGATE_ELF",
    "GAUDIUM_PLECONV_ELF",
    // QSA full attention (16Q / 2KV / 256D)
    "GAUDIUM_APREP_G2Q8_ELF",
    "GAUDIUM_APOSTF_G2Q8_ELF",
    "GAUDIUM_QSAPREP_ELF",
    "GAUDIUM_QSASCORE_ELF",
    "GAUDIUM_QSASEL_ELF",
    "GAUDIUM_QSASELB_ELF",
    "GAUDIUM_QSAGATHER_ELF",
    "GAUDIUM_QSASPSOFT_ELF",
    "GAUDIUM_QSASPOUT_ELF",
    "GAUDIUM_ASOFTCXQ_ELF",
    "GAUDIUM_ACOMB_PAIR_ELF",
    // GDN linear attention (16K / 32V / 128D)
    "GAUDIUM_PREPS_K16R2_ELF",
    "GAUDIUM_PREPSD_K16R2_ELF",
    "GAUDIUM_PREPA_K16R2_ELF",
    "GAUDIUM_PREPB_K16R2_ELF",
    "GAUDIUM_GATE_ELF",
    "GAUDIUM_GATEC_ELF",
    "GAUDIUM_GDNS_ELF",
    "GAUDIUM_CHUNK_ELF",
    "GAUDIUM_SOLVE_ELF",
    "GAUDIUM_RELAY_ELF",
    "GAUDIUM_RELAYS_ELF",
    "GAUDIUM_POSTA_ELF",
    // MoE
    "GAUDIUM_MOEROUTESG_ELF",
    "GAUDIUM_MOEACT_ELF",
    "GAUDIUM_MOEIDXGU_ELF",
    "GAUDIUM_MOEIDXGU8_ELF",
    "GAUDIUM_MOEIDXDN_ELF",
    "GAUDIUM_MOEIDXDN8_ELF",
    "GAUDIUM_MOEIDXSUM_ELF",
];

/// Returns all kernel ELF env-var keys required for a Qwen4 configuration (and optional DFlash2).
pub fn qwen4_required_elfs(spec: &ModelSpec, dflash2: Option<&DFlash2Cfg>) -> Vec<&'static str> {
    qwen4_required_elfs_with(spec, dflash2, false)
}

/// Static VLM block staging limit in `hc_comb_norm_gaudi2.c` (`sv0[24], sv1[24]` = 12 KB <= 16 KB SF-limited VLM).
pub const HC_COMB_NORM_VLM_BLOCKS: u64 = 24;
/// Maximum HC streams broadcast by `hc_comb_norm_gaudi2.c` (`inj` vector lanes 0..3).
pub const HC_COMB_NORM_MAX_STREAMS: u64 = 4;

/// Whether `gaudium_hc_comb_norm` supports `(hid, hc)` via `verified::q4_hc_comb_norm_fits`.
pub fn hc_comb_norm_ok(hid: u64, hc: u64) -> bool {
    crate::verified::q4_hc_comb_norm_fits(hid, hc, HC_COMB_NORM_VLM_BLOCKS, HC_COMB_NORM_MAX_STREAMS)
}

/// [`qwen4_required_elfs`] with optional vector-loaded GDN row kernel (`GAUDIUM_GDNV_ELF`).
pub fn qwen4_required_elfs_with(
    spec: &ModelSpec,
    dflash2: Option<&DFlash2Cfg>,
    gdn_fast: bool,
) -> Vec<&'static str> {
    let mut elfs = QWEN4_BASE_ELFS.to_vec();
    if spec.qwen4.as_ref().is_some_and(|q| hc_comb_norm_ok(spec.hidden, q.hc_count)) {
        elfs.push("GAUDIUM_HCCOMBNORM_ELF");
    }
    let sigmoid = spec.qwen4.as_ref().is_some_and(|q| q.output_gate_sigmoid);
    if sigmoid {
        elfs.push("GAUDIUM_POST_K16R2S_ELF");
        elfs.push("GAUDIUM_POSTD_K16R2S_ELF");
        elfs.push("GAUDIUM_POSTB_K16R2S_ELF");
    } else {
        elfs.push("GAUDIUM_POST_K16R2_ELF");
        elfs.push("GAUDIUM_POSTD_K16R2_ELF");
        elfs.push("GAUDIUM_POSTB_K16R2_ELF");
    }
    if gdn_fast {
        elfs.push("GAUDIUM_GDNV_ELF");
    }
    if let Some(dc) = dflash2 {
        elfs.push("GAUDIUM_ACCEPTT_ELF");
        elfs.extend_from_slice(dflash2::DFLASH2_ELFS);
        elfs.extend(dc.extra_elfs());
        if dc.ring > 0 {
            elfs.extend_from_slice(dflash2::DFLASH2_RING_ELFS);
        }
    }
    elfs
}

/// Returns the 0-based PLE layer indices validated through `verified/qwen4.bend`.
pub fn validated_ple_layers(spec: &ModelSpec) -> Result<Vec<usize>, String> {
    let Some(q4) = spec.qwen4.as_ref() else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(q4.ple_layer_ids.len());
    for &pid in &q4.ple_layer_ids {
        out.push(validate_q4_ple_layer_id(pid, spec.n_layers)?);
    }
    Ok(out)
}

/// Verified widened hyper-connection stream width (`hc_count * hidden`).
pub fn hc_stream_width(spec: &ModelSpec) -> u64 {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    validate_q4_hc(q4.hc_count, q4.hc_lowrank, spec.hidden)
        .expect("ModelSpec::validate already checked Qwen4 HC dims")
}

/// The widened stream width of `hc` streams of `hid` channels (`verified::q4_hc_stream_dim`,
/// the function [`hc_stream_width`] checks at load).
pub(super) fn hc_width(hc: u64, hid: u64) -> u64 {
    crate::verified::q4_hc_stream_dim(hc, hid)
        .expect("ModelSpec::validate already checked Qwen4 HC dims")
}

/// Appends the Hyper-Connection read-out (`W_dn` -> `silu` -> `W_up` -> `hc_mix`, plus `W_inj`
/// when `use_combine`) starting from an already-normalized residual `xn {S * H, T}`.
#[allow(clippy::too_many_arguments)]
pub fn append_hc_read_from_xn(
    gb: &mut GraphBuilder,
    xn: TensorId,
    wpfx: &str,
    apfx: &str,
    hid: u64,
    hc: u64,
    lr: u64,
    use_combine: bool,
    t: u64,
) -> (TensorId, Option<TensorId>) {
    append_hc_read_from_xn_as(
        gb,
        xn,
        wpfx,
        apfx,
        &format!("{apfx}mixed"),
        false,
        hid,
        hc,
        lr,
        use_combine,
        t,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_hc_read_from_xn_as(
    gb: &mut GraphBuilder,
    xn: TensorId,
    wpfx: &str,
    apfx: &str,
    out_name: &str,
    out_persistent: bool,
    hid: u64,
    hc: u64,
    lr: u64,
    use_combine: bool,
    t: u64,
) -> (TensorId, Option<TensorId>) {
    let rw = hc_width(hc, hid);
    let (dn, inj) = if use_combine && wpfx.starts_with('L') {
        // Trunk HC layers always compute both W_dn and W_inj on xn; fuse into one BF16 GEMM.
        let dn_inj = add_linear_bf16_interm(
            gb,
            xn,
            &format!("{wpfx}W_dn_inj"),
            rw,
            lr + hc,
            t,
            &format!("{apfx}dn_inj"),
        );
        let dn = gb.add_intermediate(format!("{apfx}dn"), SynDataType::Bf16, &[lr, t]);
        let inj = gb.add_intermediate(format!("{apfx}inj"), SynDataType::Bf16, &[hc, t]);
        gb.op_split(format!("{apfx}dn_inj_sp"), dn_inj, &[dn, inj], 0);
        (dn, Some(inj))
    } else {
        let dn = add_linear_bf16_interm(
            gb,
            xn,
            &format!("{wpfx}W_dn"),
            rw,
            lr,
            t,
            &format!("{apfx}dn"),
        );
        let inj = if use_combine {
            Some(add_linear_bf16_interm(
                gb,
                xn,
                &format!("{wpfx}W_inj"),
                rw,
                hc,
                t,
                &format!("{apfx}inj"),
            ))
        } else {
            None
        };
        (dn, inj)
    };
    let dn_act = gb.add_intermediate(format!("{apfx}dn_act"), SynDataType::Bf16, &[lr, t]);
    gb.op_silu_bf16(format!("{apfx}silu"), dn, dn_act);

    let up = add_linear_bf16_interm(
        gb,
        dn_act,
        &format!("{wpfx}W_up"),
        lr,
        rw,
        t,
        &format!("{apfx}up"),
    );

    let mixed = if out_persistent {
        gb.add_persistent_tensor(out_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(out_name, SynDataType::Bf16, &[hid, t])
    };
    gb.add_node(
        "gaudium_hc_mix",
        format!("{apfx}hc_mix"),
        &[xn, up],
        &[mixed],
        &[],
    );

    (mixed, inj)
}

/// Appends the Hyper-Connection read-out (`hc_norm` -> `W_dn` (pre-scaled by 1/S) -> `silu`
/// -> `W_up` -> `hc_mix`) and, when `use_combine`, the injection weights GEMM `W_inj`
/// (pre-scaled by 1/S).
#[allow(clippy::too_many_arguments)]
pub fn append_hc_read(
    gb: &mut GraphBuilder,
    r_in: TensorId,
    wpfx: &str,
    apfx: &str,
    hid: u64,
    hc: u64,
    lr: u64,
    use_combine: bool,
    t: u64,
) -> (TensorId, Option<TensorId>) {
    append_hc_read_as(
        gb,
        r_in,
        wpfx,
        apfx,
        &format!("{apfx}mixed"),
        false,
        hid,
        hc,
        lr,
        use_combine,
        t,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_hc_read_as(
    gb: &mut GraphBuilder,
    r_in: TensorId,
    wpfx: &str,
    apfx: &str,
    out_name: &str,
    out_persistent: bool,
    hid: u64,
    hc: u64,
    lr: u64,
    use_combine: bool,
    t: u64,
) -> (TensorId, Option<TensorId>) {
    let rw = hc_width(hc, hid);
    let w_norm = gb.get_or_add_persistent_tensor(
        format!("{wpfx}norm_w"),
        SynDataType::Bf16,
        &[hid, hc],
    );
    let xn = gb.add_intermediate(format!("{apfx}xn"), SynDataType::Bf16, &[rw, t]);
    gb.add_node(
        "gaudium_hc_norm",
        format!("{apfx}hc_norm"),
        &[r_in, w_norm],
        &[xn],
        &[],
    );
    append_hc_read_from_xn_as(
        gb,
        xn,
        wpfx,
        apfx,
        out_name,
        out_persistent,
        hid,
        hc,
        lr,
        use_combine,
        t,
    )
}

/// Appends the Hyper-Connection write-back (`gaudium_hc_combine`):
/// `R'[s] = R[s] + (2 * sigmoid(inj[s])) * blk`.
#[allow(clippy::too_many_arguments)]
pub fn append_hc_write(
    gb: &mut GraphBuilder,
    r_in: TensorId,
    blk_out: TensorId,
    inj: TensorId,
    apfx: &str,
    out_name: &str,
    out_persistent: bool,
    rw: u64,
    t: u64,
) -> TensorId {
    let r_out = if out_persistent {
        gb.add_persistent_tensor(out_name, SynDataType::Bf16, &[rw, t])
    } else {
        gb.add_intermediate(out_name, SynDataType::Bf16, &[rw, t])
    };
    gb.add_node(
        "gaudium_hc_combine",
        format!("{apfx}hc_comb"),
        &[r_in, blk_out, inj],
        &[r_out],
        &[],
    );
    r_out
}

/// Fused Hyper-Connection write-back + next per-stream RMSNorm (`gaudium_hc_comb_norm`):
/// computes `R'` and `hc_norm(R', next_w_norm)` in one TPC node without re-reading `R'` from HBM.
#[allow(clippy::too_many_arguments)]
pub fn append_hc_write_norm(
    gb: &mut GraphBuilder,
    r_in: TensorId,
    blk_out: TensorId,
    inj: TensorId,
    next_w_norm_name: &str,
    apfx: &str,
    out_name: &str,
    out_persistent: bool,
    next_xn_name: &str,
    hid: u64,
    hc: u64,
    t: u64,
) -> (TensorId, TensorId) {
    let rw = hc_width(hc, hid);
    let w_norm = gb.get_or_add_persistent_tensor(next_w_norm_name, SynDataType::Bf16, &[hid, hc]);
    let r_out = if out_persistent {
        gb.add_persistent_tensor(out_name, SynDataType::Bf16, &[rw, t])
    } else {
        gb.add_intermediate(out_name, SynDataType::Bf16, &[rw, t])
    };
    let next_xn = gb.add_intermediate(next_xn_name, SynDataType::Bf16, &[rw, t]);
    gb.add_node(
        "gaudium_hc_comb_norm",
        format!("{apfx}hc_comb_norm"),
        &[r_in, blk_out, inj, w_norm],
        &[r_out, next_xn],
        &[],
    );
    (r_out, next_xn)
}

/// Collapses a multi-stream residual `R {S * H, T}` into its branch mean `{H, T}` (used for
/// DFlash2 target feature capture at `target_layer_ids`).
#[allow(clippy::too_many_arguments)]
pub fn append_hc_mean(
    gb: &mut GraphBuilder,
    r_in: TensorId,
    out_name: &str,
    out_persistent: bool,
    apfx: &str,
    hid: u64,
    hc: u64,
    t: u64,
) -> TensorId {
    assert!(hc >= 2, "HC mean requires hc_count >= 2");
    let parts: Vec<TensorId> = (0..hc)
        .map(|s| gb.add_intermediate(format!("{apfx}ms{s}"), SynDataType::Bf16, &[hid, t]))
        .collect();
    gb.op_split(format!("{apfx}msplit"), r_in, &parts, 0);

    // Pairwise binary tree sum so 4 streams sum as (s0 + s1) + (s2 + s3).
    let mut cur = parts;
    let mut round = 0usize;
    while cur.len() > 1 {
        let mut next = Vec::with_capacity(cur.len().div_ceil(2));
        let mut i = 0;
        while i + 1 < cur.len() {
            let s = gb.add_intermediate(
                format!("{apfx}madd_{round}_{i}"),
                SynDataType::Bf16,
                &[hid, t],
            );
            gb.op_add_bf16(format!("{apfx}madd_{round}_{i}"), cur[i], cur[i + 1], s);
            next.push(s);
            i += 2;
        }
        if i < cur.len() {
            next.push(cur[i]);
        }
        cur = next;
        round += 1;
    }

    let q_scale = gb.get_or_add_persistent_tensor("q4_quarter", SynDataType::Bf16, &[1, 1]);
    let out = if out_persistent {
        gb.add_persistent_tensor(out_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(out_name, SynDataType::Bf16, &[hid, t])
    };
    gb.op_mult_bf16(format!("{apfx}mscale"), cur[0], q_scale, out);
    out
}

/// Appends the PLE sublayer (`key_proj`, `value_proj`, `norm_key`, `norm_query`, `ple_gate`,
/// `norm_conv`, `ple_conv` with the rolling conv state of [`ple_state_rows`] rows + residual add).
/// Load refuses a checkpoint whose conv is not [`PLE_CONV_TAPS`] taps at [`PLE_CONV_DILATION`].
#[allow(clippy::too_many_arguments)]
pub fn append_ple_sublayer(
    gb: &mut GraphBuilder,
    r_in: TensorId,
    pre_qn: Option<TensorId>,
    ple_emb: TensorId,
    slot: TensorId,
    wpfx: &str,
    spfx: &str,
    out_name: &str,
    out_persistent: bool,
    hid: u64,
    hc: u64,
    ple_dim: u64,
    t: u64,
    ns: u64,
    write_ckpt: bool,
) -> TensorId {
    let rw = hc_width(hc, hid);
    let pk = add_linear_bf16_interm(
        gb,
        ple_emb,
        &format!("{wpfx}W_ple_k"),
        ple_dim,
        rw,
        t,
        &format!("{spfx}ple_k"),
    );
    let pv = add_linear_bf16_interm(
        gb,
        ple_emb,
        &format!("{wpfx}W_ple_v"),
        ple_dim,
        hid,
        t,
        &format!("{spfx}ple_v"),
    );

    let nk_w = gb.get_or_add_persistent_tensor(
        format!("{wpfx}ple_nk_w"),
        SynDataType::Bf16,
        &[hid, hc],
    );
    let nc_w = gb.get_or_add_persistent_tensor(
        format!("{wpfx}ple_nc_w"),
        SynDataType::Bf16,
        &[hid, hc],
    );

    let kn = gb.add_intermediate(format!("{spfx}ple_kn"), SynDataType::Bf16, &[rw, t]);
    gb.add_node(
        "gaudium_hc_norm",
        format!("{spfx}ple_nk"),
        &[pk, nk_w],
        &[kn],
        &[],
    );

    let qn = match pre_qn {
        Some(q) => q,
        None => {
            let nq_w = gb.get_or_add_persistent_tensor(
                format!("{wpfx}ple_nq_w"),
                SynDataType::Bf16,
                &[hid, hc],
            );
            let q = gb.add_intermediate(format!("{spfx}ple_qn"), SynDataType::Bf16, &[rw, t]);
            gb.add_node(
                "gaudium_hc_norm",
                format!("{spfx}ple_nq"),
                &[r_in, nq_w],
                &[q],
                &[],
            );
            q
        }
    };

    let gv = gb.add_intermediate(format!("{spfx}ple_gv"), SynDataType::Bf16, &[rw, t]);
    gb.add_node(
        "gaudium_ple_gate",
        format!("{spfx}ple_gate"),
        &[kn, qn, pv],
        &[gv],
        &[],
    );

    let cn = gb.add_intermediate(format!("{spfx}ple_cn"), SynDataType::Bf16, &[rw, t]);
    gb.add_node(
        "gaudium_hc_norm",
        format!("{spfx}ple_nc"),
        &[gv, nc_w],
        &[cn],
        &[],
    );

    let hist = ple_state_rows();
    let ps_in =
        gb.add_persistent_tensor(format!("{spfx}ps_in"), SynDataType::Float, &[rw, hist, ns]);
    let conv_w = gb.get_or_add_persistent_tensor(
        format!("{wpfx}ple_conv_w"),
        SynDataType::Float,
        &[rw, PLE_CONV_TAPS],
    );
    let r_out = if out_persistent {
        gb.add_persistent_tensor(out_name, SynDataType::Bf16, &[rw, t])
    } else {
        gb.add_intermediate(out_name, SynDataType::Bf16, &[rw, t])
    };
    let ck_slots = if write_ckpt { t } else { 1 };
    let ps_ck = gb.add_persistent_tensor(
        format!("{spfx}ps_ck"),
        SynDataType::Float,
        &[rw, hist, ck_slots],
    );
    let ps_out =
        gb.add_persistent_tensor(format!("{spfx}ps_out"), SynDataType::Float, &[rw, hist]);
    let flags = u32_params(&[if write_ckpt { 1u32 } else { 0u32 }]);
    gb.add_node(
        "gaudium_ple_conv",
        format!("{spfx}ple_conv"),
        &[cn, gv, r_in, ps_in, conv_w, slot],
        &[r_out, ps_ck, ps_out],
        &flags,
    );
    r_out
}

/// Appends the Gated DeltaNet (`linear_attention`) sublayer for Qwen4 (no input norm: `x` is
/// already mixed by `attn_hyper_connection`; uses sigmoid output gate when `output_gate_sigmoid`).
#[allow(clippy::too_many_arguments)]
pub fn append_q4_gdn_sublayer(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    slot: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
    ns: u64,
    write_ckpt: bool,
    gdn_fast: bool,
) -> TensorId {
    append_q4_gdn_sublayer_cal(gb, spec, x, slot, wpfx, spfx, t, ns, write_ckpt, gdn_fast, false)
}

#[allow(clippy::too_many_arguments)]
fn append_q4_gdn_sublayer_cal(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    slot: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
    ns: u64,
    write_ckpt: bool,
    gdn_fast: bool,
    keep_cal: bool,
) -> TensorId {
    let hid = spec.hidden;
    let hk = spec.gdn_k_heads;
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    let qkv = spec.gdn_qkv_dim();
    let qkvz_dim = spec.gdn_qkvz_dim();
    let ba_dim = spec.gdn_ba_dim();
    let hvp = spec.gdn_hvp();
    let sigmoid = spec.qwen4.as_ref().is_some_and(|q| q.output_gate_sigmoid);

    let (qkvz, ba) = if wpfx.starts_with('L') && !gb.fp8_weights() {
        let qkvzba = add_linear_bf16_interm(
            gb,
            x,
            &format!("{wpfx}W_qkvzba"),
            hid,
            qkvz_dim + ba_dim,
            t,
            &format!("{spfx}qkvzba"),
        );
        let qkvz = gb.add_intermediate(format!("{spfx}qkvz"), SynDataType::Bf16, &[qkvz_dim, t]);
        let ba = gb.add_intermediate(format!("{spfx}ba"), SynDataType::Bf16, &[ba_dim, t]);
        gb.op_split(format!("{spfx}qkvzba_sp"), qkvzba, &[qkvz, ba], 0);
        (qkvz, ba)
    } else {
        let qkvz = add_linear_bf16_interm(
            gb,
            x,
            &format!("{wpfx}W_qkvz"),
            hid,
            qkvz_dim,
            t,
            &format!("{spfx}qkvz"),
        );
        let ba = add_linear_bf16_interm(
            gb,
            x,
            &format!("{wpfx}W_ba"),
            hid,
            ba_dim,
            t,
            &format!("{spfx}ba"),
        );
        (qkvz, ba)
    };

    let conv_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_w"), SynDataType::Float, &[qkv, 4]);
    let conv_b =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_b"), SynDataType::Float, &[qkv]);
    let cs_in =
        gb.add_persistent_tensor(format!("{spfx}cs_in"), SynDataType::Float, &[qkv, 3, ns]);
    let cs_out =
        gb.add_persistent_tensor(format!("{spfx}cs_out"), SynDataType::Float, &[qkv, 3]);
    let a_log = gb.get_or_add_persistent_tensor(format!("{wpfx}A_log"), SynDataType::Float, &[hvp]);
    let dt_bias =
        gb.get_or_add_persistent_tensor(format!("{wpfx}dt_bias"), SynDataType::Float, &[hvp]);
    let s_in =
        gb.add_persistent_tensor(format!("{spfx}S_in"), SynDataType::Float, &[64, 256, hv, ns]);
    let s_out =
        gb.add_persistent_tensor(format!("{spfx}S_out"), SynDataType::Float, &[64, 256, hv]);
    let norm_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}norm_w"), SynDataType::Float, &[dl]);
    let core = if keep_cal {
        gb.add_persistent_tensor(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t])
    } else {
        gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t])
    };

    if crate::verified::q4_gdn_chunked_ok(t, Q4_GDN_CHUNK, write_ckpt) {
        let c = Q4_GDN_CHUNK;
        let nchk = crate::verified::q4_gdn_chunk_count(t, c);
        let f32t = SynDataType::Float;
        let cs_ckpt = gb.add_intermediate(format!("{spfx}cs_ckpt"), f32t, &[qkv, 3, 1]);
        let y = gb.add_intermediate(format!("{spfx}y"), f32t, &[dl, t, 2 * hk]);
        let q = gb.add_intermediate(format!("{spfx}q"), f32t, &[dl, c, hv, nchk]);
        let k = gb.add_intermediate(format!("{spfx}k"), f32t, &[dl, c, hv, nchk]);
        let v = gb.add_intermediate(format!("{spfx}v"), f32t, &[dl, c, hv, nchk]);
        // bit 5: chunked layout, bit 6: row-parallel build, high 16 bits: chunk size C
        let pf = 32u32 | ((c as u32) << 16) | 64u32;
        gb.add_node(
            "gaudium_gdn_prepa",
            format!("{spfx}gdn_prepa"),
            &[qkvz, conv_w, cs_in, conv_b, slot],
            &[y, v, cs_out, cs_ckpt],
            &u32_params(&[pf]),
        );
        gb.add_node(
            "gaudium_gdn_prepb",
            format!("{spfx}gdn_prepb"),
            &[y],
            &[q, k],
            &u32_params(&[c as u32]),
        );
        let gate = gb.add_intermediate(format!("{spfx}gb"), f32t, &[128, t]);
        gb.add_node(
            "gaudium_gdn_gate",
            format!("{spfx}gdn_gate"),
            &[ba, a_log, dt_bias],
            &[gate],
            &u32_params(&[c as u32]),
        );
        let s0 = gb.add_intermediate(format!("{spfx}mS0"), f32t, &[128, 128, hv, 1]);
        gb.add_node(
            "gaudium_gdn_relayout",
            format!("{spfx}relay_in"),
            &[s_in, slot],
            &[s0],
            &u32_params(&[0u32]),
        );
        let (x_all, s_last) =
            crate::engine::qwen3::prefill::append_chunk_core(gb, spfx, c, nchk, hv, s0, q, k, v, gate);
        gb.add_node(
            "gaudium_gdn_relayout",
            format!("{spfx}relay_out"),
            &[s_last],
            &[s_out],
            &u32_params(&[1u32]),
        );
        let rn = gb.add_intermediate(format!("{spfx}rn"), f32t, &[64, t, hv]);
        gb.add_node(
            "gaudium_gdn_posta",
            format!("{spfx}gdn_posta"),
            &[x_all],
            &[rn],
            &u32_params(&[c as u32]),
        );
        // Node param bit 30 selects the sigmoid-gate postb build (`GAUDIUM_POSTB_K16R2S_ELF`).
        let postb_param = (c as u32) | if sigmoid { 1u32 << 30 } else { 0u32 };
        gb.add_node(
            "gaudium_gdn_postb",
            format!("{spfx}gdn_postb"),
            &[x_all, qkvz, norm_w, rn],
            &[core],
            &u32_params(&[postb_param]),
        );
    } else {
        let ck_slots = if write_ckpt { t } else { 1 };
        let cs_ckpt = gb.add_persistent_tensor(
            format!("{spfx}cs_ckpt"),
            SynDataType::Float,
            &[qkv, 3, ck_slots],
        );

        let q = gb.add_intermediate(format!("{spfx}q"), SynDataType::Float, &[dl, hv, t]);
        let k = gb.add_intermediate(format!("{spfx}k"), SynDataType::Float, &[dl, hv, t]);
        let v = gb.add_intermediate(format!("{spfx}v"), SynDataType::Float, &[dl, hv, t]);
        // the two kernels read their flags differently: `gaudium_gdn_prep` writes `cs_ckpt` on bit 1
        // (bit 0 adds the conv bias, which this model does not have), `gaudium_gdn_f32` writes its
        // per-row state checkpoints on bit 0
        let prep_flag = u32_params(&[if write_ckpt { 2u32 } else { 0u32 }]);
        let ck_flag = u32_params(&[if write_ckpt { 1u32 } else { 0u32 }]);
        gb.add_node(
            "gaudium_gdn_prep",
            format!("{spfx}gdn_prep"),
            &[qkvz, conv_w, cs_in, conv_b, slot],
            &[q, k, v, cs_out, cs_ckpt],
            &prep_flag,
        );

        let eg = gb.add_intermediate(format!("{spfx}eg"), SynDataType::Float, &[hvp, t]);
        let beta = gb.add_intermediate(format!("{spfx}beta"), SynDataType::Float, &[hvp, t]);
        gb.add_node(
            "gaudium_gdn_gate",
            format!("{spfx}gdn_gate"),
            &[ba, a_log, dt_bias],
            &[eg, beta],
            &[],
        );

        let s_ckpt = gb.add_persistent_tensor(
            format!("{spfx}S_ckpt"),
            SynDataType::Float,
            &[64, 256, hv, ck_slots],
        );
        let o = gb.add_intermediate(format!("{spfx}o"), SynDataType::Float, &[dl, hv, t]);
        let gdn_op = if gdn_fast && t <= 32 {
            "gaudium_gdn_f32v"
        } else {
            "gaudium_gdn_f32"
        };
        gb.add_node(
            gdn_op,
            format!("{spfx}gdn"),
            &[s_in, q, k, v, eg, beta, slot],
            &[o, s_out, s_ckpt],
            &ck_flag,
        );

        // Flag bit 10 (1024) selects the sigmoid-gate K<hk>R<rep>S build in gdn_glue.cpp.
        let post_flag = u32_params(&[if sigmoid { 1u32 << 10 } else { 0u32 }]);
        gb.add_node(
            "gaudium_gdn_post",
            format!("{spfx}gdn_post"),
            &[o, qkvz, norm_w],
            &[core],
            &post_flag,
        );
    }

    add_linear_bf16_interm(
        gb,
        core,
        &format!("{wpfx}W_o"),
        hv * dl,
        hid,
        t,
        &format!("{spfx}attn"),
    )
}

/// Appends the Qwen Sparse Attention (QSA) sublayer for Qwen4 using the unified gathered sparse
/// core (`gaudium_qsa_prep` -> MME indexer dot -> `gaudium_qsa_score` -> `gaudium_qsa_select`
/// `-DBITMAP` -> `gaudium_qsa_gather` -> MME QK/PV -> `gaudium_qsa_sp_softmax` ->
/// `gaudium_qsa_sp_out` -> `gaudium_attn_post_f32` -> `W_o`).
#[allow(clippy::too_many_arguments)]
pub fn append_q4_qsa_sublayer(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
    nch: u64,
    lmax: u64,
) -> TensorId {
    append_q4_qsa_sublayer_cal(
        gb, spec, x, cursor, rope_c, rope_s, wpfx, spfx, t, nch, lmax, false, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_q4_qsa_sublayer_cal(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
    nch: u64,
    lmax: u64,
    chunked_qsa: bool,
    keep_cal: bool,
) -> TensorId {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = crate::core::qwen4::attn_group(nh, nkv);
    let qg_dim = spec.qg_dim();
    let kvd = spec.kv_dim();
    let iqk_dim = crate::core::qwen4::qsa_proj_dim(q4.indexer_n_heads, q4.indexer_kv_heads, q4.indexer_head_dim)
        .expect("QSA indexer dims are checked at load");
    let id = q4.indexer_head_dim;
    let nb = crate::core::qwen4::qsa_partition(lmax, q4.indexer_compress_ratio).0;
    let cache_b = nkv * nch;

    // 1. Q+gate, K, V, and indexer QK projections (fused on trunk layers)
    let (qg, k, v, iqk) = if wpfx.starts_with('L') && !gb.fp8_weights() {
        let all = add_linear_bf16_interm(
            gb,
            x,
            &format!("{wpfx}W_qkv_iqk"),
            hid,
            qg_dim + kvd + kvd + iqk_dim,
            t,
            &format!("{spfx}qkv_iqk"),
        );
        let qg = gb.add_intermediate(format!("{spfx}qg"), SynDataType::Bf16, &[qg_dim, t]);
        let k = gb.add_intermediate(format!("{spfx}k"), SynDataType::Bf16, &[kvd, t]);
        let v = gb.add_intermediate(format!("{spfx}v"), SynDataType::Bf16, &[kvd, t]);
        let iqk = gb.add_intermediate(format!("{spfx}iqk"), SynDataType::Bf16, &[iqk_dim, t]);
        gb.op_split(format!("{spfx}qkv_iqk_sp"), all, &[qg, k, v, iqk], 0);
        (qg, k, v, iqk)
    } else if wpfx.starts_with('L') {
        let qkv = add_linear_bf16_interm(
            gb,
            x,
            &format!("{wpfx}W_qkv"),
            hid,
            qg_dim + kvd + kvd,
            t,
            &format!("{spfx}qkv"),
        );
        let qg = gb.add_intermediate(format!("{spfx}qg"), SynDataType::Bf16, &[qg_dim, t]);
        let k = gb.add_intermediate(format!("{spfx}k"), SynDataType::Bf16, &[kvd, t]);
        let v = gb.add_intermediate(format!("{spfx}v"), SynDataType::Bf16, &[kvd, t]);
        gb.op_split(format!("{spfx}qkv_sp"), qkv, &[qg, k, v], 0);
        let iqk = add_linear_bf16_interm(
            gb,
            x,
            &format!("{wpfx}W_iqk"),
            hid,
            iqk_dim,
            t,
            &format!("{spfx}iqk"),
        );
        (qg, k, v, iqk)
    } else {
        let qg = add_linear_bf16_interm(
            gb,
            x,
            &format!("{wpfx}W_qg"),
            hid,
            qg_dim,
            t,
            &format!("{spfx}qg"),
        );
        let k = add_linear_bf16_interm(
            gb,
            x,
            &format!("{wpfx}W_k"),
            hid,
            kvd,
            t,
            &format!("{spfx}k"),
        );
        let v = add_linear_bf16_interm(
            gb,
            x,
            &format!("{wpfx}W_v"),
            hid,
            kvd,
            t,
            &format!("{spfx}v"),
        );
        let iqk = add_linear_bf16_interm(
            gb,
            x,
            &format!("{wpfx}W_iqk"),
            hid,
            iqk_dim,
            t,
            &format!("{spfx}iqk"),
        );
        (qg, k, v, iqk)
    };

    // 2. Attention prep with compact Q (`qb` has nch = 1 while kcache/vcache hold nch chunks)
    let qn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}qn_w"), SynDataType::Float, &[dh]);
    let kn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}kn_w"), SynDataType::Float, &[dh]);
    let qb = gb.add_intermediate(format!("{spfx}qb"), SynDataType::Bf16, &[dh, gq * t, nkv]);
    let kcache = gb.add_persistent_tensor(
        format!("{spfx}kcache"),
        SynDataType::Bf16,
        &[dh, KV_CHUNK, cache_b],
    );
    let vcache = gb.add_persistent_tensor(
        format!("{spfx}vcache"),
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

    // 3. QSA indexer prep: query norm+RoPE, raw key -> ikcache, block key -> ibcache
    let iqn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}iqn_w"), SynDataType::Float, &[id]);
    let ikn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}ikn_w"), SynDataType::Float, &[id]);
    let qi = gb.add_intermediate(
        format!("{spfx}qi"),
        SynDataType::Bf16,
        &[id, q4.indexer_n_heads * t],
    );
    let ikcache = gb.add_persistent_tensor(
        format!("{spfx}ikcache"),
        SynDataType::Bf16,
        &[id, lmax],
    );
    let ibcache = gb.add_persistent_tensor(
        format!("{spfx}ibcache"),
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

    // 4..12. Chunked masked QSA core (prefill <= Q4_QSA_CHUNKED_MAX_CHUNKS) or gathered QSA core.
    if chunked_qsa {
        append_q4_qsa_chunked_core_cal(
            gb, spec, qb, qi, qg, kcache, vcache, ibcache, cursor, wpfx, spfx, t, nch, lmax,
            keep_cal,
        )
    } else {
        append_q4_qsa_core_at_cal(
            gb, spec, qb, qi, qg, kcache, vcache, ibcache, cursor, 0, wpfx, spfx, t, lmax, keep_cal,
        )
    }
}

/// Chunked masked QSA prefill core (`qsa_dot` -> `qsa_score` -> `qsa_select` -> per-chunk
/// `QK -> gaudium_attn_softmax_chunk(-DQSA -DFASTEXP) -> PV` -> `gaudium_attn_combine` ->
/// `gaudium_attn_post_f32` -> `W_o`). Avoids per-token `qsa_gather` (`kg`/`vg`) copies when the
/// active prefix fits within `Q4_QSA_CHUNKED_MAX_CHUNKS` chunks.
#[allow(clippy::too_many_arguments)]
fn append_q4_qsa_chunked_core_cal(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    qb: TensorId,
    qi: TensorId,
    qg: TensorId,
    kcache: TensorId,
    vcache: TensorId,
    ibcache: TensorId,
    cursor: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
    nch: u64,
    lmax: u64,
    keep_cal: bool,
) -> TensorId {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = crate::core::qwen4::attn_group(nh, nkv);
    let r = gq * t;
    let nblk = crate::core::qwen4::qsa_partition(q4.indexer_budget, q4.indexer_compress_ratio).0;
    let nb = crate::core::qwen4::qsa_partition(lmax, q4.indexer_compress_ratio).0;
    let nw = lmax.div_ceil(2048);

    // 4. Indexer block scores over the active prefix: isc {NB, 4T} = qi @ ibcache^T
    let isc = gb.add_intermediate(
        format!("{spfx}isc"),
        SynDataType::Float,
        &[nb, q4.indexer_n_heads * t],
    );
    gb.op_gemm(format!("{spfx}qsa_dot"), qi, ibcache, isc, false, true);

    // 5. ReLU-sum across 4 indexer heads -> iss {NB, T}
    let iss = gb.add_intermediate(format!("{spfx}iss"), SynDataType::Float, &[nb, t]);
    let qsa_sel_params = u32_params(&[0u32, 0u32, nblk as u32]); // coff=0, mode=0, nblk
    gb.add_node(
        "gaudium_qsa_score",
        format!("{spfx}qsa_score"),
        &[isc, cursor, cursor],
        &[iss],
        &qsa_sel_params,
    );

    // 6. Exact top-K block selection -> mask words qsel {64, NW, T} (no bitmap needed)
    let qsel = gb.add_intermediate(format!("{spfx}qsel"), SynDataType::Int32, &[64, nw, t]);
    gb.add_node(
        "gaudium_qsa_select",
        format!("{spfx}qsa_select"),
        &[iss, cursor, cursor],
        &[qsel],
        &qsa_sel_params,
    );

    // 7..10. Per-chunk QK -> QSA masked fastexp softmax -> PV over active chunks 0..nch
    let (kc_views, vc_views) = if nch == 1 {
        (vec![kcache], vec![vcache])
    } else {
        let kc: Vec<TensorId> = (0..nch)
            .map(|c0| {
                gb.add_intermediate(
                    format!("{spfx}kc{c0}"),
                    SynDataType::Bf16,
                    &[dh, KV_CHUNK, nkv],
                )
            })
            .collect();
        let vc: Vec<TensorId> = (0..nch)
            .map(|c0| {
                gb.add_intermediate(
                    format!("{spfx}vc{c0}"),
                    SynDataType::Bf16,
                    &[dh, KV_CHUNK, nkv],
                )
            })
            .collect();
        gb.op_split(format!("{spfx}kc_sp"), kcache, &kc, 2);
        gb.op_split(format!("{spfx}vc_sp"), vcache, &vc, 2);
        (kc, vc)
    };
    let mut aops = Vec::with_capacity(nch as usize);
    let mut sts = Vec::with_capacity(nch as usize);
    let mut prev_pv = None;
    for c0 in 0..nch as usize {
        let cp = format!("{spfx}c{c0}_");
        let sc = gb.add_intermediate(format!("{cp}scores"), SynDataType::Float, &[KV_CHUNK, r, nkv]);
        let qk_node = gb.op_batch_gemm(format!("{cp}qk"), qb, kc_views[c0], sc, false, true);
        if let Some(prev) = prev_pv {
            // Serialize chunk score/P buffers so Synapse reuses one chunk's workspace across chunks.
            gb.add_dependency(prev, qk_node);
        }
        let pg = gb.add_intermediate(format!("{cp}P"), SynDataType::Bf16, &[KV_CHUNK, r, nkv]);
        let stg = gb.add_intermediate(
            format!("{cp}stats"),
            SynDataType::Float,
            &[64, 2, r, nkv],
        );
        let pbase = (c0 as u64 * KV_CHUNK) as u32;
        gb.add_node(
            "gaudium_attn_softmax_chunk",
            format!("{cp}qsa_soft"),
            &[sc, cursor, qsel],
            &[pg, stg],
            &u32_params(&[
                t as u32,
                1u32,
                0u32,
                0u32,
                1u32,
                pbase,
                q4.indexer_budget as u32,
            ]),
        );
        let ag = gb.add_intermediate(format!("{cp}ao_part"), SynDataType::Float, &[dh, r, nkv]);
        let pv_node = gb.op_batch_gemm(format!("{cp}pv"), pg, vc_views[c0], ag, false, false);
        prev_pv = Some(pv_node);
        aops.push(ag);
        sts.push(stg);
    }

    // 11. Merge chunks -> ao {256, GQ*T, NKV}
    let ao = gb.add_intermediate(format!("{spfx}ao"), SynDataType::Float, &[dh, r, nkv]);
    let comb_params = u32_params(&[nch as u32, 2u32]); // paired-row unrolled combine
    if nch == 1 {
        gb.add_node(
            "gaudium_attn_combine",
            format!("{spfx}combine"),
            &[aops[0], sts[0]],
            &[ao],
            &comb_params,
        );
    } else {
        let b = nkv * nch;
        let ao_part = gb.add_intermediate(format!("{spfx}ao_part"), SynDataType::Float, &[dh, r, b]);
        let stats =
            gb.add_intermediate(format!("{spfx}stats"), SynDataType::Float, &[64, 2, r, b]);
        gb.op_concat(format!("{spfx}ao_cat"), &aops, ao_part, 2);
        gb.op_concat(format!("{spfx}st_cat"), &sts, stats, 3);
        gb.add_node(
            "gaudium_attn_combine",
            format!("{spfx}combine"),
            &[ao_part, stats],
            &[ao],
            &comb_params,
        );
    }

    // 12. Output gate (`* sigmoid(gate)`) -> core {NH*DH, T} -> W_o -> attn {H, T}
    let core = if keep_cal {
        gb.add_persistent_tensor(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, t])
    } else {
        gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, t])
    };
    gb.add_node(
        "gaudium_attn_post_f32",
        format!("{spfx}attn_post"),
        &[ao, qg],
        &[core],
        &[],
    );
    add_linear_bf16_interm(
        gb,
        core,
        &format!("{wpfx}W_o"),
        nh * dh,
        hid,
        t,
        &format!("{spfx}attn"),
    )
}

/// Gathered QSA sparse attention core starting from prepped queries (`qb`, `qi`), output gate
/// (`qg`), and caches (`kcache`, `vcache`, `ibcache`) at `cursor + coff` (`coff` is signed `i32`
/// bit-cast to `u32`, e.g. `0` for in-place passes or `u32::MAX` (`-1`) for the accepted row of
/// an MTP catch-up anchored at `cursor_out`).
#[allow(clippy::too_many_arguments)]
pub(super) fn append_q4_qsa_core_at(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    qb: TensorId,
    qi: TensorId,
    qg: TensorId,
    kcache: TensorId,
    vcache: TensorId,
    ibcache: TensorId,
    cursor: TensorId,
    coff: u32,
    wpfx: &str,
    spfx: &str,
    t: u64,
    lmax: u64,
) -> TensorId {
    append_q4_qsa_core_at_cal(
        gb, spec, qb, qi, qg, kcache, vcache, ibcache, cursor, coff, wpfx, spfx, t, lmax, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_q4_qsa_core_at_cal(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    qb: TensorId,
    qi: TensorId,
    qg: TensorId,
    kcache: TensorId,
    vcache: TensorId,
    ibcache: TensorId,
    cursor: TensorId,
    coff: u32,
    wpfx: &str,
    spfx: &str,
    t: u64,
    lmax: u64,
    keep_cal: bool,
) -> TensorId {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = crate::core::qwen4::attn_group(nh, nkv);
    let nblk = crate::core::qwen4::qsa_partition(q4.indexer_budget, q4.indexer_compress_ratio).0;
    let g_slots = qsa_gather_slots_checked(nblk).expect("QSA gather slots overflow");
    let nb = crate::core::qwen4::qsa_partition(lmax, q4.indexer_compress_ratio).0;
    let nw = lmax.div_ceil(2048);
    let nbw = nb.div_ceil(2048);
    let bt = nkv * t;

    // 4. Indexer block scores: isc {NB, 4T} = qi {128, 4T} @ ibcache^T {NB, 128}
    let isc = gb.add_intermediate(
        format!("{spfx}isc"),
        SynDataType::Float,
        &[nb, q4.indexer_n_heads * t],
    );
    gb.op_gemm(format!("{spfx}qsa_dot"), qi, ibcache, isc, false, true);

    // 5. ReLU-sum across 4 indexer heads -> iss {NB, T}
    let iss = gb.add_intermediate(format!("{spfx}iss"), SynDataType::Float, &[nb, t]);
    let qsa_sel_params = u32_params(&[coff, 0u32, nblk as u32]); // coff, mode=0, nblk
    gb.add_node(
        "gaudium_qsa_score",
        format!("{spfx}qsa_score"),
        &[isc, cursor, cursor],
        &[iss],
        &qsa_sel_params,
    );

    // 6. Exact top-K block selection with -DBITMAP output (`qbm`)
    let qsel = gb.add_intermediate(format!("{spfx}qsel"), SynDataType::Int32, &[64, nw, t]);
    let qbm = gb.add_intermediate(format!("{spfx}qbm"), SynDataType::Int32, &[64, nbw, t]);
    gb.add_node(
        "gaudium_qsa_select",
        format!("{spfx}qsa_select"),
        &[iss, cursor, cursor],
        &[qsel, qbm],
        &qsa_sel_params,
    );

    // 7. Gather selected K/V blocks + tail into fixed-size slots {256, G, NKV*T}
    let q2 = gb.add_intermediate(format!("{spfx}q2"), SynDataType::Bf16, &[dh, gq, bt]);
    let kg = gb.add_intermediate(format!("{spfx}kg"), SynDataType::Bf16, &[dh, g_slots, bt]);
    let vg = gb.add_intermediate(format!("{spfx}vg"), SynDataType::Bf16, &[dh, g_slots, bt]);
    let gather_params = u32_params(&[coff, nblk as u32]); // coff, nblk
    gb.add_node(
        "gaudium_qsa_gather",
        format!("{spfx}qsa_gather"),
        &[qb, kcache, vcache, qbm, cursor],
        &[q2, kg, vg],
        &gather_params,
    );

    // 8. Gathered QK^T batch GEMM -> scores {G, GQ, NKV*T}
    let scores = gb.add_intermediate(format!("{spfx}scores"), SynDataType::Float, &[g_slots, gq, bt]);
    gb.op_batch_gemm(format!("{spfx}qk"), q2, kg, scores, false, true);

    // 9. Sparse softmax over gathered slots -> P {G, GQ, NKV*T}, stats {64, 2, GQ, NKV*T}
    let pm = gb.add_intermediate(format!("{spfx}P"), SynDataType::Bf16, &[g_slots, gq, bt]);
    let stats = gb.add_intermediate(
        format!("{spfx}stats"),
        SynDataType::Float,
        &[64, 2, gq, bt],
    );
    let sp_sm_params = u32_params(&[t as u32, coff, nblk as u32]); // T, coff, nblk
    gb.add_node(
        "gaudium_qsa_sp_softmax",
        format!("{spfx}qsa_soft"),
        &[scores, cursor],
        &[pm, stats],
        &sp_sm_params,
    );

    // 10. Gathered PV batch GEMM -> ao_part {256, GQ, NKV*T}
    let ao_part = gb.add_intermediate(format!("{spfx}ao_part"), SynDataType::Float, &[dh, gq, bt]);
    gb.op_batch_gemm(format!("{spfx}pv"), pm, vg, ao_part, false, false);

    // 11. Normalise and reshape into combine layout -> ao {256, GQ*T, NKV}
    let ao = gb.add_intermediate(format!("{spfx}ao"), SynDataType::Float, &[dh, gq * t, nkv]);
    let sp_out_params = u32_params(&[t as u32, coff, 0u32]); // T, coff, dlim=0
    gb.add_node(
        "gaudium_qsa_sp_out",
        format!("{spfx}qsa_out"),
        &[ao_part, stats, cursor],
        &[ao],
        &sp_out_params,
    );

    // 12. Output gate (`* sigmoid(gate)`) -> core {NH*DH, T} -> W_o -> attn {H, T}
    let core = if keep_cal {
        gb.add_persistent_tensor(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, t])
    } else {
        gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, t])
    };
    gb.add_node(
        "gaudium_attn_post_f32",
        format!("{spfx}attn_post"),
        &[ao, qg],
        &[core],
        &[],
    );

    add_linear_bf16_interm(
        gb,
        core,
        &format!("{wpfx}W_o"),
        nh * dh,
        hid,
        t,
        &format!("{spfx}attn"),
    )
}

/// Appends one complete Qwen4 decoder layer (attention/GDN HC + MoE HC) to `gb`.
/// When `pre_xn` is `Some`, skips the leading `ahc_hc_norm`. When `next_norm` is `Some((w, xn))`
/// and `hc_comb_norm_ok`, fuses the trailing `mhc_comb` with that next `hc_norm`.
#[allow(clippy::too_many_arguments)]
fn append_q4_decoder_layer(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    r_in: TensorId,
    pre_xn: Option<TensorId>,
    next_norm: Option<(&str, &str)>,
    is_full_attn: bool,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    slot: TensorId,
    wpfx: &str,
    spfx: &str,
    out_name: &str,
    out_persistent: bool,
    t: u64,
    nch: u64,
    lmax: u64,
    ns: u64,
    write_ckpt: bool,
    gdn_fast: bool,
    routed_group: u64,
    chunked_qsa: bool,
    keep_cal: bool,
) -> (TensorId, Option<TensorId>) {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let rw = hc_width(hc, hid);
    let fuse_hc = hc_comb_norm_ok(hid, hc);

    // 1. Attention / GDN Hyper-Connection read -> token mixer -> HC write (+ fused mhc norm)
    let h_name = format!("{spfx}h");
    let (x_attn, inj_attn) = match pre_xn {
        Some(xn) => append_hc_read_from_xn_as(
            gb,
            xn,
            &format!("{wpfx}ahc_"),
            &format!("{spfx}ahc_"),
            &h_name,
            keep_cal,
            hid,
            hc,
            lr,
            true,
            t,
        ),
        None => append_hc_read_as(
            gb,
            r_in,
            &format!("{wpfx}ahc_"),
            &format!("{spfx}ahc_"),
            &h_name,
            keep_cal,
            hid,
            hc,
            lr,
            true,
            t,
        ),
    };
    let attn_out = if is_full_attn {
        append_q4_qsa_sublayer_cal(
            gb,
            spec,
            x_attn,
            cursor,
            rope_c,
            rope_s,
            wpfx,
            spfx,
            t,
            nch,
            lmax,
            chunked_qsa,
            keep_cal,
        )
    } else {
        append_q4_gdn_sublayer_cal(
            gb, spec, x_attn, slot, wpfx, spfx, t, ns, write_ckpt, gdn_fast, keep_cal,
        )
    };
    let (r_mid, mhc_xn) = if fuse_hc {
        let (rm, xn) = append_hc_write_norm(
            gb,
            r_in,
            attn_out,
            inj_attn.expect("attn HC combine"),
            &format!("{wpfx}mhc_norm_w"),
            &format!("{spfx}ahc_"),
            &format!("{spfx}r_mid"),
            false,
            &format!("{spfx}mhc_xn"),
            hid,
            hc,
            t,
        );
        (rm, Some(xn))
    } else {
        let rm = append_hc_write(
            gb,
            r_in,
            attn_out,
            inj_attn.expect("attn HC combine"),
            &format!("{spfx}ahc_"),
            &format!("{spfx}r_mid"),
            false,
            rw,
            t,
        );
        (rm, None)
    };

    // 2. MLP Hyper-Connection read -> MoE (or dense MLP) -> HC write (+ optional fused next norm)
    let h2_name = format!("{spfx}h2");
    let (x_mlp, inj_mlp) = match mhc_xn {
        Some(xn) => append_hc_read_from_xn_as(
            gb,
            xn,
            &format!("{wpfx}mhc_"),
            &format!("{spfx}mhc_"),
            &h2_name,
            keep_cal,
            hid,
            hc,
            lr,
            true,
            t,
        ),
        None => append_hc_read_as(
            gb,
            r_mid,
            &format!("{wpfx}mhc_"),
            &format!("{spfx}mhc_"),
            &h2_name,
            keep_cal,
            hid,
            hc,
            lr,
            true,
            t,
        ),
    };
    let moe_mode = crate::verified::q4_routed_moe_mode(
        spec.moe_routed,
        gb.fp8_weights(),
        keep_cal,
        wpfx.starts_with('L'),
    );
    let mlp_out = append_moe_sublayer_with(
        gb,
        spec,
        x_mlp,
        wpfx,
        spfx,
        t,
        true,
        routed_group,
        true,
        moe_mode,
        keep_cal,
    );
    match (fuse_hc, next_norm) {
        (true, Some((nw, nxn))) => {
            let (r_out, next_xn) = append_hc_write_norm(
                gb,
                r_mid,
                mlp_out,
                inj_mlp.expect("mlp HC combine"),
                nw,
                &format!("{spfx}mhc_"),
                out_name,
                out_persistent,
                nxn,
                hid,
                hc,
                t,
            );
            (r_out, Some(next_xn))
        }
        _ => {
            let r_out = append_hc_write(
                gb,
                r_mid,
                mlp_out,
                inj_mlp.expect("mlp HC combine"),
                &format!("{spfx}mhc_"),
                out_name,
                out_persistent,
                rw,
                t,
            );
            (r_out, None)
        }
    }
}

// ============================================================================
// Prefill recipes (power-of-2 tile decomposition: generic single-layer graphs)
// ============================================================================

/// Embed gather: `ids {t}` -> `x0 {H, t}` (kept 1-stream so vision embeddings can overwrite
/// image-pad rows before expanding into the 4-stream HC residual).
pub fn build_q4_embed_graph(spec: &ModelSpec, t: u64) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_q4_embed_T{t}"));
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[t]);
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[spec.hidden, spec.vocab]);
    let x0 = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[spec.hidden, t]);
    gb.op_gather_bf16("embed", table, ids, x0, 1);
    gb
}

/// Expands 1-stream embeddings `x0 {H, t}` into the `S`-stream HC residual `R_out {S*H, t}`.
pub fn build_q4_hc_expand_graph(spec: &ModelSpec, t: u64) -> GraphBuilder {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let mut gb = GraphBuilder::new(format!("g_q4_hcexp_T{t}"));
    let x0 = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[hid, t]);
    let r_out = gb.add_persistent_tensor("R_out", SynDataType::Bf16, &[hc_width(hc, hid), t]);
    let copies: Vec<TensorId> = vec![x0; hc as usize];
    gb.op_concat("hc_expand", &copies, r_out, 0);
    gb
}

/// Collapses `R_in {S*H, t}` into its branch mean `tap_out {H, t}` (for prefill DFlash2 taps).
pub fn build_q4_hc_mean_graph(spec: &ModelSpec, t: u64) -> GraphBuilder {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let mut gb = GraphBuilder::new(format!("g_q4_hcmean_T{t}"));
    let r_in = gb.add_persistent_tensor("R_in", SynDataType::Bf16, &[hc_width(hc, hid), t]);
    let _ = append_hc_mean(&mut gb, r_in, "tap_out", true, "hm_", hid, hc, t);
    gb
}

/// Standalone PLE prefill tile recipe (`R_in {RW, t}, ple_emb {PE, t}, L_ps_in -> R_out, L_ps_out`).
pub fn build_q4_prefill_ple_graph(
    spec: &ModelSpec,
    t: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let rw = hc_width(hc, hid);
    let mut gb = GraphBuilder::new(format!("g_q4_ple_T{t}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let r_in = gb.add_persistent_tensor("R_in", SynDataType::Bf16, &[rw, t]);
    let ple_emb = gb.add_persistent_tensor("ple_emb", SynDataType::Bf16, &[q4.ple_embed_dim, t]);
    let slot = gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]);
    let _ = append_ple_sublayer(
        &mut gb,
        r_in,
        None,
        ple_emb,
        slot,
        "L_",
        "L_",
        "R_out",
        true,
        hid,
        hc,
        q4.ple_embed_dim,
        t,
        1,
        false,
    );
    gb
}

/// Generic prefill GDN + MoE layer recipe (`L_` weights/state, `R_in -> R_out`).
pub fn build_q4_prefill_gdn_layer_graph(
    spec: &ModelSpec,
    t: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_q4_prefill_gdn_layer_graph_with(spec, t, false, elf_hashes)
}

/// [`build_q4_prefill_gdn_layer_graph`] with optional FP8 calibration site persistence (`keep_cal`).
pub fn build_q4_prefill_gdn_layer_graph_with(
    spec: &ModelSpec,
    t: u64,
    keep_cal: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let rw = hc_stream_width(spec);
    let tag = if spec.fp8_weights {
        "_fp8"
    } else if keep_cal {
        "_cal"
    } else {
        ""
    };
    let mme_tag = if crate::verified::q4_gdn_chunked_ok(t, Q4_GDN_CHUNK, false) {
        "_mme"
    } else {
        ""
    };
    let mut gb = GraphBuilder::new(format!("g_q4_pf_gdn{mme_tag}_T{t}{tag}"));
    gb.set_fp8_weights(spec.fp8_weights);
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let r_in = gb.add_persistent_tensor("R_in", SynDataType::Bf16, &[rw, t]);
    let slot = gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]);
    // Dummy ids not used for GDN
    let dummy = slot;
    let _ = append_q4_decoder_layer(
        &mut gb,
        spec,
        r_in,
        None,
        None,
        false,
        dummy,
        dummy,
        dummy,
        slot,
        "L_",
        "L_",
        "R_out",
        true,
        t,
        1,
        KV_CHUNK,
        1,
        false,
        false,
        t,
        false,
        keep_cal,
    );
    gb
}

/// Generic prefill QSA + MoE layer recipe (`L_` weights/caches, `R_in -> R_out`).
pub fn build_q4_prefill_qsa_layer_graph(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_q4_prefill_qsa_layer_graph_with(spec, t, lmax, nch, false, elf_hashes)
}

/// [`build_q4_prefill_qsa_layer_graph`] with optional FP8 calibration site persistence (`keep_cal`).
pub fn build_q4_prefill_qsa_layer_graph_with(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    keep_cal: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let rw = hc_stream_width(spec);
    let chunked_qsa = crate::verified::q4_qsa_use_chunked(nch, Q4_QSA_CHUNKED_MAX_CHUNKS);
    let qsa_tag = if chunked_qsa { "_qchk" } else { "" };
    let tag = if spec.fp8_weights {
        "_fp8"
    } else if keep_cal {
        "_cal"
    } else {
        ""
    };
    let mut gb = GraphBuilder::new(format!("g_q4_pf_qsa{qsa_tag}_T{t}_C{nch}{tag}"));
    gb.set_fp8_weights(spec.fp8_weights);
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let r_in = gb.add_persistent_tensor("R_in", SynDataType::Bf16, &[rw, t]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    let dummy = cursor;
    let _ = append_q4_decoder_layer(
        &mut gb,
        spec,
        r_in,
        None,
        None,
        true,
        cursor,
        rope_c,
        rope_s,
        dummy,
        "L_",
        "L_",
        "R_out",
        true,
        t,
        nch,
        lmax,
        1,
        false,
        false,
        t,
        chunked_qsa,
        keep_cal,
    );
    gb
}

/// Final `T = 1` readout graph: `R_last {RW, 1}` -> `F_hc_mixer` -> `W_lm` -> `logits {V, 1}` + `tokens {1, 1}`.
pub fn build_q4_head_t1_graph(spec: &ModelSpec, elf_hashes: &[(String, String)]) -> GraphBuilder {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let rw = hc_width(hc, hid);
    let mut gb = GraphBuilder::new("g_q4_head_T1");
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let r_last = gb.add_persistent_tensor("R_last", SynDataType::Bf16, &[rw, 1]);
    let (h_final, _) = append_hc_read(&mut gb, r_last, "F_hc_", "F_", hid, hc, lr, false, 1);
    let lm_w = if spec.tie_word_embeddings {
        "embed_table"
    } else {
        "W_lm"
    };
    let logits = add_linear_bf16(&mut gb, h_final, lm_w, hid, spec.vocab, 1, "logits");
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, 1]);
    gb.op_argmax_bf16("argmax", logits, tokens, 0);
    gb
}

// ============================================================================
// Monolithic decode recipes (K = 0 single-token and DFlash2 verify + draft)
// ============================================================================

/// Monolithic `T = 1` K = 0 decode step graph (all layers, PLE inline, final HC mixer, lm_head, argmax).
pub fn build_q4_decode_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_q4_decode_step_graph_with(spec, lmax, nch, false, elf_hashes)
}

/// [`build_q4_decode_step_graph`] with optional vector-loaded GDN row kernel (`gdn_fast`).
pub fn build_q4_decode_step_graph_with(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    gdn_fast: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let rw = hc_width(hc, hid);
    let ple_layers = validated_ple_layers(spec).expect("validated PLE layers");

    let fp8_tag = if spec.fp8_weights { "_fp8" } else { "" };
    let mut gb = GraphBuilder::new(format!("g_q4_step_T1_C{nch}{fp8_tag}"));
    gb.set_fp8_weights(spec.fp8_weights);
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }

    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[1]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let slot = gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]);
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);

    let x0 = gb.add_intermediate("x0", SynDataType::Bf16, &[hid, 1]);
    gb.op_gather_bf16("embed", table, ids, x0, 1);
    let mut r = gb.add_intermediate("R0", SynDataType::Bf16, &[rw, 1]);
    let copies = vec![x0; hc as usize];
    gb.op_concat("hc_expand", &copies, r, 0);

    let n_layers = spec.n_layers as usize;
    let mut pending_xn: Option<TensorId> = None;
    for l in 0..n_layers {
        let lpfx = format!("L{l}_");
        let layer_pre_xn = if ple_layers.contains(&l) {
            let ple_emb = gb.add_persistent_tensor(
                format!("{lpfx}ple_emb"),
                SynDataType::Bf16,
                &[q4.ple_embed_dim, 1],
            );
            r = append_ple_sublayer(
                &mut gb,
                r,
                pending_xn.take(),
                ple_emb,
                slot,
                &lpfx,
                &lpfx,
                &format!("{lpfx}r_ple"),
                false,
                hid,
                hc,
                q4.ple_embed_dim,
                1,
                1,
                false,
            );
            None
        } else {
            pending_xn.take()
        };
        let (next_w, next_xn_name) = if l + 1 < n_layers {
            if ple_layers.contains(&(l + 1)) {
                (format!("L{}_ple_nq_w", l + 1), format!("L{}_ple_qn", l + 1))
            } else {
                (format!("L{}_ahc_norm_w", l + 1), format!("L{}_ahc_xn", l + 1))
            }
        } else {
            ("F_hc_norm_w".to_string(), "F_xn".to_string())
        };
        let (r_next, next_xn) = append_q4_decoder_layer(
            &mut gb,
            spec,
            r,
            layer_pre_xn,
            Some((&next_w, &next_xn_name)),
            spec.is_full_attention_layer(l),
            cursor,
            rope_c,
            rope_s,
            slot,
            &lpfx,
            &lpfx,
            &format!("{lpfx}R_out"),
            false,
            1,
            nch,
            lmax,
            1,
            false,
            gdn_fast,
            MOE_GROUP_ROWS,
            false,
            false,
        );
        r = r_next;
        pending_xn = next_xn;
    }

    gb.set_fp8_weights(false);
    let (h_final, _) = match pending_xn {
        Some(xn) => append_hc_read_from_xn(&mut gb, xn, "F_hc_", "F_", hid, hc, lr, false, 1),
        None => append_hc_read(&mut gb, r, "F_hc_", "F_", hid, hc, lr, false, 1),
    };
    let lm_w = if spec.tie_word_embeddings {
        "embed_table"
    } else {
        "W_lm"
    };
    let logits = add_linear_bf16(&mut gb, h_final, lm_w, hid, spec.vocab, 1, "logits");
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, 1]);
    gb.op_argmax_bf16("argmax", logits, tokens, 0);
    gb
}

/// Monolithic speculative verify + DFlash2 draft step (`T = block`, `ns` checkpoint slots):
/// runs all Qwen4 layers with GDN/PLE checkpointing (`write_ckpt = true`), captures 4-stream mean
/// taps after `dc.taps`, verifies via `gaudium_accept_t`, and runs `dflash2::append_step_drafter`
/// in ONE `synLaunch`.
#[allow(clippy::too_many_arguments)]
pub fn build_q4_spec_dflash2_step_graph(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_q4_spec_dflash2_step_graph_with(spec, dc, lmax, nch, t, ns, false, elf_hashes)
}

/// Outputs of the target trunk verify + chain-accept section shared by every speculative step.
pub(super) struct SpecTrunkVerify {
    pub layer_out: Vec<TensorId>,
    pub cursor: TensorId,
    pub depth: TensorId,
    pub tokens: TensorId,
    pub a_out: TensorId,
    pub cursor_out: TensorId,
}

/// Appends the full Qwen4 target trunk verify (`t` rows, `ns` checkpoint slots), final mixer,
/// LM head, argmax, and `gaudium_accept_t` chain acceptance onto `gb`.
#[allow(clippy::too_many_arguments)]
pub(super) fn append_q4_spec_trunk_verify(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    gdn_fast: bool,
) -> SpecTrunkVerify {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let rw = hc_width(hc, hid);
    let ple_layers = validated_ple_layers(spec).expect("validated PLE layers");

    gb.set_fp8_weights(spec.fp8_weights);
    let i32s = SynDataType::Int32;
    let ids = gb.add_persistent_tensor("ids", i32s, &[t]);
    let cursor = gb.add_persistent_tensor("cursor", i32s, &[1]);
    let slot = gb.add_persistent_tensor("a_in", i32s, &[1]);
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);

    let x0 = gb.add_intermediate("x0", SynDataType::Bf16, &[hid, t]);
    gb.op_gather_bf16("embed", table, ids, x0, 1);
    let mut r = gb.add_intermediate("R0", SynDataType::Bf16, &[rw, t]);
    let copies = vec![x0; hc as usize];
    gb.op_concat("hc_expand", &copies, r, 0);

    let n_layers = spec.n_layers as usize;
    let mut layer_out: Vec<TensorId> = Vec::with_capacity(n_layers);
    let mut pending_xn: Option<TensorId> = None;
    for l in 0..n_layers {
        let lpfx = format!("L{l}_");
        let layer_pre_xn = if ple_layers.contains(&l) {
            let ple_emb = gb.add_persistent_tensor(
                format!("{lpfx}ple_emb"),
                SynDataType::Bf16,
                &[q4.ple_embed_dim, t],
            );
            r = append_ple_sublayer(
                gb,
                r,
                pending_xn.take(),
                ple_emb,
                slot,
                &lpfx,
                &lpfx,
                &format!("{lpfx}r_ple"),
                false,
                hid,
                hc,
                q4.ple_embed_dim,
                t,
                ns,
                true,
            );
            None
        } else {
            pending_xn.take()
        };
        let (next_w, next_xn_name) = if l + 1 < n_layers {
            if ple_layers.contains(&(l + 1)) {
                (format!("L{}_ple_nq_w", l + 1), format!("L{}_ple_qn", l + 1))
            } else {
                (format!("L{}_ahc_norm_w", l + 1), format!("L{}_ahc_xn", l + 1))
            }
        } else {
            ("F_hc_norm_w".to_string(), "F_xn".to_string())
        };
        let (r_next, next_xn) = append_q4_decoder_layer(
            gb,
            spec,
            r,
            layer_pre_xn,
            Some((&next_w, &next_xn_name)),
            spec.is_full_attention_layer(l),
            cursor,
            rope_c,
            rope_s,
            slot,
            &lpfx,
            &lpfx,
            &format!("{lpfx}R_out"),
            false,
            t,
            nch,
            lmax,
            ns,
            true,
            gdn_fast,
            MOE_GROUP_ROWS,
            false,
            false,
        );
        r = r_next;
        pending_xn = next_xn;
        layer_out.push(r);
    }

    // Drafter / MTP sections appended after the trunk stay BF16.
    gb.set_fp8_weights(false);
    let (h_final, _) = match pending_xn {
        Some(xn) => append_hc_read_from_xn(gb, xn, "F_hc_", "F_", hid, hc, lr, false, t),
        None => append_hc_read(gb, r, "F_hc_", "F_", hid, hc, lr, false, t),
    };
    let lm_w = if spec.tie_word_embeddings {
        "embed_table"
    } else {
        "W_lm"
    };
    let logits = add_linear_bf16_interm(gb, h_final, lm_w, hid, spec.vocab, t, "logits");
    let tokens = gb.add_intermediate("tokens", i32s, &[1, t]);
    gb.op_argmax_bf16("argmax", logits, tokens, 0);

    // Chain acceptance tables (`parent[i] = i - 1`, `depth[i] = i`)
    let parent = gb.get_or_add_persistent_tensor("sp_parent", i32s, &[t]);
    let depth = gb.get_or_add_persistent_tensor("sp_depth", i32s, &[t]);
    let a_out = gb.add_persistent_tensor("a_out", i32s, &[1]);
    let cursor_out = gb.add_intermediate("cursor_out", i32s, &[1]);
    let emitted = gb.add_persistent_tensor("emitted", i32s, &[t]);
    let fix_out = gb.add_intermediate("fix_out", i32s, &[2]);
    gb.add_node(
        "gaudium_accept_t",
        "accept",
        &[ids, tokens, cursor, parent, depth],
        &[a_out, cursor_out, emitted, fix_out],
        &[],
    );

    SpecTrunkVerify {
        layer_out,
        cursor,
        depth,
        tokens,
        a_out,
        cursor_out,
    }
}

/// [`build_q4_spec_dflash2_step_graph`] with optional vector-loaded GDN row kernel (`gdn_fast`).
#[allow(clippy::too_many_arguments)]
pub fn build_q4_spec_dflash2_step_graph_with(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    gdn_fast: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;

    let fp8_tag = if spec.fp8_weights { "_fp8" } else { "" };
    let mut gb = GraphBuilder::new(format!("g_q4_spec_df2_T{t}_C{nch}{fp8_tag}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }

    let tr = append_q4_spec_trunk_verify(&mut gb, spec, lmax, nch, t, ns, gdn_fast);

    // Collapse the 4 HC residual streams at each DFlash2 tap layer via branch mean -> {H, t}
    let taps: Vec<TensorId> = dc
        .taps
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            append_hc_mean(
                &mut gb,
                tr.layer_out[l],
                &format!("df_tap_{i}"),
                false,
                &format!("dft{i}_"),
                hid,
                hc,
                t,
            )
        })
        .collect();

    dflash2::append_step_drafter(
        &mut gb,
        spec,
        dc,
        &taps,
        t,
        tr.cursor,
        tr.depth,
        tr.tokens,
        tr.a_out,
        tr.cursor_out,
        lmax,
    );

    gb
}

/// Experimental DFlash2 speculative step with a 1-row native MTP gate (`mtp_gate_id {1}`).
#[allow(clippy::too_many_arguments)]
pub fn build_q4_spec_dflash2_mtp_gate_step_graph_with(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    gdn_fast: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;

    let fp8_tag = if spec.fp8_weights { "_fp8" } else { "" };
    let mut gb = GraphBuilder::new(format!("g_q4_spec_df2_mtpg_T{t}_V{}_C{nch}{fp8_tag}", dc.nvd));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }

    let tr = append_q4_spec_trunk_verify(&mut gb, spec, lmax, nch, t, ns, gdn_fast);
    let r_last = *tr.layer_out.last().expect("at least one trunk layer");

    let taps: Vec<TensorId> = dc
        .taps
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            append_hc_mean(
                &mut gb,
                tr.layer_out[l],
                &format!("df_tap_{i}"),
                false,
                &format!("dft{i}_"),
                hid,
                hc,
                t,
            )
        })
        .collect();

    dflash2::append_step_drafter(
        &mut gb,
        spec,
        dc,
        &taps,
        t,
        tr.cursor,
        tr.depth,
        tr.tokens,
        tr.a_out,
        tr.cursor_out,
        lmax,
    );

    let (_, d1, _, _, _) = super::mtp::append_q4_mtp_catchup_d1(
        &mut gb,
        spec,
        r_last,
        tr.tokens,
        tr.cursor,
        tr.a_out,
        t,
        nch,
        lmax,
        dc.nvd,
        dflash2::DV_HEAD,
        dflash2::DV_IDS,
    );
    let gate_out = gb.add_persistent_tensor("mtp_gate_id", SynDataType::Int32, &[1]);
    gb.op_reshape("mtp_gate_out", d1, gate_out);

    gb
}
