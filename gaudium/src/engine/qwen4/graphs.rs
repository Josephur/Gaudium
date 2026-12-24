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

use crate::core::qwen4::{
    qsa_gather_plan_row_bytes, qsa_gather_row_bytes_checked, qsa_gather_slots_checked,
    qsa_gather_span, qsa_gather_subtile, qsa_qb_rows, qsa_qb_view, qsa_span_cols, qsa_sub_coff,
    validate_q4_hc, validate_q4_ple_layer_id,
};
use crate::engine::mme_moe::DirectGrouped;
use crate::engine::moe::{append_moe_sublayer_with, MOE_GROUP_ROWS};
use crate::engine::qwen3::spec::dflash2::{self, DFlash2Cfg};
use crate::engine::qwen3::spec::dspine::{cat_slot_cols, packed_rows, split_slot_cols, StepSlot};
use crate::engine::qwen3::{add_linear_bf16_interm, KV_CHUNK};
use crate::engine::qwen3::lanes_rt::slot_pfx;
use crate::engine::qwen3::spec::replay as spec_replay;
use crate::engine::sampler::{append_sampler_as, SamplerAt, SAMPLER_ELFS};
use crate::model_spec::ModelSpec;
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, NodeId, TensorId};
use crate::synapse::ops::u32_params;

/// Tokens per QSA index block the QSA kernels are built for (`gaudium_qsa_prep`,
/// `gaudium_qsa_gather` and `gaudium_qsa_select` group 4 cache rows per block).
pub const QSA_KERNEL_GROUP: u64 = 4;
/// Vectors of local memory `gaudium_qsa_select` keeps per row (`NVV` in
/// `kernels/tpc/qsa_select_gaudi2.c`).
pub const QSA_SELECT_VLM_VECTORS: u64 = 304;
/// Index blocks one of those vectors marks in the kernel's tie bitmap (64 lanes of 32 bits).
pub const QSA_SELECT_BLOCKS_PER_VECTOR: u64 = 2048;
/// Index blocks `gaudium_qsa_select` can rank in one row: the blocks its tie bitmap has a bit
/// for. The glue refuses a wider score tensor.
pub const QSA_SELECT_MAX_BLOCKS: u64 = QSA_SELECT_VLM_VECTORS * QSA_SELECT_BLOCKS_PER_VECTOR;
/// Taps of the PLE conv `gaudium_ple_conv` is built for (`out[t] = sum_k w[k] x[t - (3 - k) * d]`).
pub const PLE_CONV_TAPS: u64 = 4;
/// Dilation of the PLE conv `gaudium_ple_conv` is built for (its taps read `t - 9`, `t - 6`, `t - 3`, `t`).
pub const PLE_CONV_DILATION: u64 = 3;
/// RMSNorm epsilon `gaudium_hc_norm` and `gaudium_hc_comb_norm` are built with.
pub const HC_NORM_EPS: f64 = 1e-6;
/// Chunk width (rows) of the MME GDN prefill recurrence.
pub const Q4_GDN_CHUNK: u64 = crate::engine::qwen3::prefill::GDN_CHUNK;
/// Maximum active KV chunks (× 4096 tokens = 16,384) handled by chunked masked QSA prefill
/// before switching to gathered sparse QSA.
pub const Q4_QSA_CHUNKED_MAX_CHUNKS: u64 = 4;
/// Per-sub-tile intermediate workspace budget (bytes) for serialized gathered-QSA prefill
/// sub-tiles (`verified::q4_qsa_gather_subtile`). At 1.5 GiB, Qwen4-35B-A3B at 253,952 ctx
/// (`~5.75 MiB/row` conservative sum across the twelve kernel intermediates reused per sub-tile)
/// runs 8 serialized 256-row sub-tiles inside a 2,048-row outer tile (~1.44 GiB of those
/// intermediates), while decode (`T = 1`), speculative verify (`T <= 8`), and narrow tiles
/// (`T <= 256`) remain unsplit. The budget bounds only those intermediates, not the recipe's whole
/// workspace: on the card the compiled `g_q4_pf_qsa_T2048_C62` recipe needed 2,954.09 MiB of
/// workspace, and the sealed shared workspace grew from 2.35 GiB to 2.88 GiB at that context.
pub const Q4_QSA_GATHER_WS_BUDGET: u64 = 1536 * 1024 * 1024;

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
    qwen4_required_elfs_for(spec, dflash2, gdn_fast, false, false)
}

/// Returns all base, GDN, DFlash2, replay, and batched-lane kernel ELFs required by Qwen4.
pub fn qwen4_required_elfs_for(
    spec: &ModelSpec,
    dflash2: Option<&DFlash2Cfg>,
    gdn_fast: bool,
    replay: bool,
    batched_lanes: bool,
) -> Vec<&'static str> {
    qwen4_required_elfs_for_mode(spec, dflash2, gdn_fast, replay, batched_lanes, false)
}

/// [`qwen4_required_elfs_for`] with optional Wave MME routed-MoE kernels (`mme_wave`).
pub fn qwen4_required_elfs_for_mode(
    spec: &ModelSpec,
    dflash2: Option<&DFlash2Cfg>,
    gdn_fast: bool,
    replay: bool,
    batched_lanes: bool,
    mme_wave: bool,
) -> Vec<&'static str> {
    let mut elfs = QWEN4_BASE_ELFS.to_vec();
    let hc_norm_ok = spec
        .qwen4
        .as_ref()
        .is_some_and(|q| hc_comb_norm_ok(spec.hidden, q.hc_count));
    if hc_norm_ok {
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
    if spec.fp8_weights {
        elfs.push("GAUDIUM_MOEACT_FP8_ELF");
        elfs.push("GAUDIUM_HCCOMB_FP8_ELF");
        if hc_norm_ok {
            elfs.push("GAUDIUM_HCCOMBNORM_FP8_ELF");
        }
        elfs.push("GAUDIUM_APOSTF_FP8_G2Q8_ELF");
        if sigmoid {
            elfs.push("GAUDIUM_POSTD_FP8_K16R2S_ELF");
        } else {
            elfs.push("GAUDIUM_POSTD_FP8_K16R2_ELF");
        }
    }
    if gdn_fast {
        elfs.push("GAUDIUM_GDNV_ELF");
    }
    if replay && spec.n_linear_layers() > 0 {
        elfs.push(spec_replay::GDNR_ELF);
    }
    if batched_lanes {
        elfs.extend_from_slice(SAMPLER_ELFS);
    }
    if let Some(dc) = dflash2 {
        elfs.push("GAUDIUM_ACCEPTT_ELF");
        elfs.extend_from_slice(dflash2::DFLASH2_ELFS);
        if batched_lanes {
            elfs.extend_from_slice(dflash2::DFLASH2_LANE_ELFS);
        }
        elfs.extend(dc.extra_elfs());
        if dc.ring > 0 {
            elfs.extend_from_slice(dflash2::DFLASH2_RING_ELFS);
        }
    }
    if mme_wave {
        for &e in crate::engine::mme_moe::mme_wave_required_elfs(spec) {
            if !elfs.contains(&e) {
                elfs.push(e);
            }
        }
    }
    elfs
}

/// Active context rows visible in a QSA step/prefill graph with `nch` chunks of [`KV_CHUNK`].
/// Keeps `ibcache.dim1 * compress_ratio >= ikcache.dim1` in `gaudium_qsa_prep` while letting
/// `qsa_dot`, `qsa_score`, and `qsa_select` scan only `nch * (KV_CHUNK / 4)` blocks instead of
/// `lmax / 4`.
pub(super) fn q4_active_ctx(nch: u64, lmax: u64) -> u64 {
    crate::core::qwen4::active_ctx_rows(nch, KV_CHUNK, lmax)
}

/// Verified per-row gathered-QSA footprint (`verified::q4_qsa_gather_row_bytes`) of a graph whose
/// active context is `ctx` rows.
pub(super) fn qsa_gather_row_bytes_at(spec: &ModelSpec, ctx: u64) -> u64 {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let nkv = spec.n_kv_heads;
    let gq = crate::core::qwen4::attn_group(spec.n_heads, nkv);
    let nblk = crate::core::qwen4::qsa_partition(q4.indexer_budget, q4.indexer_compress_ratio).0;
    let g_slots = qsa_gather_slots_checked(nblk).expect("QSA gather slots overflow");
    let nb = crate::core::qwen4::qsa_partition(ctx, q4.indexer_compress_ratio).0;
    qsa_gather_row_bytes_checked(
        spec.head_dim,
        g_slots,
        gq,
        nkv,
        nb,
        q4.indexer_n_heads,
        ctx.div_ceil(2048),
        nb.div_ceil(2048),
    )
    .expect("QSA gather row bytes overflow")
}

/// Rows per serialized gathered-QSA sub-tile of a `t`-row tile whose active context is `ctx`, in a
/// build whose shared workspace was planned with the gathered-QSA graph at `plan_ctx`
/// (`verified::q4_qsa_gather_plan_row_bytes` then `verified::q4_qsa_gather_subtile`).
pub(super) fn qsa_gather_subtile_rows(spec: &ModelSpec, t: u64, ctx: u64, plan_ctx: u64) -> u64 {
    let rb = qsa_gather_plan_row_bytes(
        qsa_gather_row_bytes_at(spec, ctx),
        qsa_gather_row_bytes_at(spec, plan_ctx),
    );
    qsa_gather_subtile(t, rb, Q4_QSA_GATHER_WS_BUDGET)
}

/// `coff` (an `i32` bit-cast to `u32`, as the QSA kernels read it) moved `rows` rows later, or an
/// error when the result leaves the `i32` range instead of wrapping. The shift and the range
/// check are `verified::q4_qsa_sub_coff` / `q4_qsa_coff_fits` over the Nat encoding
/// `coff + 2^31` (`i32::MIN` -> 0, `i32::MAX` -> `u32::MAX`); this only encodes and decodes.
pub(super) fn qsa_shift_coff(coff: u32, rows: u64) -> Result<u32, String> {
    const BIAS: i64 = 1 << 31;
    let enc = (i64::from(coff as i32) + BIAS) as u64;
    qsa_sub_coff(enc, rows, u64::from(u32::MAX))
        .map(|v| (v as i64 - BIAS) as i32 as u32)
        .ok_or_else(|| {
            format!("qwen4: QSA cursor offset {} + {rows} rows leaves the kernel's i32 range", coff as i32)
        })
}

/// How a gathered-QSA core sizes its serialized sub-tiles
/// (`verified::q4_qsa_gather_plan_row_bytes`, `verified::q4_qsa_gather_subtile`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QsaPlan {
    /// A graph of a build whose sealed shared workspace was planned with the gathered-QSA graph
    /// at this active context: sub-tiles are sized from at least that graph's row bytes, so a
    /// narrower context bucket never takes wider sub-tiles than the plan.
    Planned(u64),
    /// A step graph (decode, lanes, MTP, DFlash2) whose rows fit one sub-tile at its own context.
    /// No plan bounds its workspace, so a step graph that would need sub-tiles records a build
    /// error ([`GraphBuilder::fail`]) instead of splitting unprotected.
    // TODO(rusty-bends-overhaul): an Unsplit gathered-QSA core is built only when
    // q4_qsa_gather_subtile(t, row_bytes(ctx), budget) >= t.
    Unsplit,
    /// A Direct wide prompt step, any width: Direct plans the step's scratch from this very graph
    /// and admits it against the card's HBM, so no Synapse workspace budget splits its rows.
    // TODO(rusty-bends-overhaul): a whole core is built only for a graph no Synapse recipe is
    // compiled from, and its gather and score planes are inside the planned scratch.
    Whole,
}

/// One slot (lane) inside a batched Qwen4 decode or speculative verify step.
#[derive(Clone, Debug)]
pub struct Q4StepSlot {
    /// Tensor name prefix for this slot's state/caches (`""` for solo, `"s0_"`.. for lanes).
    pub pfx: String,
    /// Number of token rows for this slot (`1` for K=0 decode, `>= 1` for speculative verify).
    pub t: u64,
    /// Scalar cursor `{1}` for QSA RoPE/selection and GDN replay boundary checks.
    pub cursor: TensorId,
    /// Scalar GDN/PLE checkpoint or replay slot selector `{1}`.
    pub slot: TensorId,
    /// Boundary cursor `{1}` for GDN replay (`None` = checkpoint / K=0 mode; next to replay
    /// slots, one plain K=0 row: [`q4_slot_state_form`]).
    pub rp_first: Option<TensorId>,
    /// Number of checkpoint/replay ring rows `ns` for this slot's GDN/PLE buffers.
    pub ns: u64,
}

/// Is any slot of this step in the GDN replay form?
fn q4_step_replays(slots: &[Q4StepSlot]) -> bool {
    slots.iter().any(|s| s.rp_first.is_some())
}

/// One slot's `(replay, write_ckpt)` GDN / PLE state form inside a step. A slot without a
/// replay cursor in a replay step is an ordinary `K = 0` row: it keeps the plain step's single
/// state (`S_in {.., 1}` -> `S_out`, `cs_in` -> `cs_out`, `ps_in` -> `ps_out`) and takes no
/// replay ring and no per-row checkpoint. Every step whose slots agree gets its step's form back.
// TODO(rusty-bends-overhaul): prove a plain slot has exactly one row and one state row, that it
// reads and writes only its own lane's `K = 0` tensors, and that a step whose slots all agree
// maps to `(step_replay, write_ckpt)` unchanged.
fn q4_slot_state_form(step_replay: bool, write_ckpt: bool, sl: &Q4StepSlot) -> (bool, bool) {
    let plain = step_replay && sl.rp_first.is_none();
    assert!(
        !plain || (sl.t == 1 && sl.ns == 1),
        "a plain slot in a replay step is one K=0 row with one state row (t={}, ns={})",
        sl.t,
        sl.ns
    );
    (step_replay && !plain, write_ckpt && !plain)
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
    // Both projections reduce the same BF16 row. The aligned weights are adjacent
    // in HBM, so one MME operation can produce both sets of output columns.
    let packed = use_combine
        && gb.mme_wave()
        && (2..=8).contains(&t)
        && wpfx.starts_with('L')
        && wpfx.ends_with("_ahc_")
        && crate::verified::q4_rows_bytes(rw, lr, 2)
            .is_some_and(|bytes| bytes.is_multiple_of(crate::verified::ikh_buf_unit()));
    let (dn, packed_inj) = if packed {
        let ty = SynDataType::Bf16;
        let weights =
            gb.get_or_add_persistent_tensor(format!("{wpfx}W_dn_inj"), ty, &[rw, lr + hc]);
        let both = gb.add_intermediate(format!("{apfx}joint_y"), ty, &[lr + hc, t]);
        gb.op_gemm(format!("{apfx}dn_inj_gemm"), xn, weights, both, false, true);
        let dn = gb.add_intermediate(format!("{apfx}dn"), ty, &[lr, t]);
        let inj = gb.add_intermediate(format!("{apfx}inj"), ty, &[hc, t]);
        gb.op_split(format!("{apfx}joint_split"), both, &[dn, inj], 0);
        (dn, Some(inj))
    } else {
        let dn = add_linear_bf16_interm(
            gb, xn, &format!("{wpfx}W_dn"), rw, lr, t, &format!("{apfx}dn"),
        );
        (dn, None)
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

    let inj = packed_inj.or_else(|| {
        use_combine.then(|| {
            add_linear_bf16_interm(
                gb, xn, &format!("{wpfx}W_inj"), rw, hc, t, &format!("{apfx}inj"),
            )
        })
    });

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

/// Fused FP8-scaled Hyper-Connection write-back (`gaudium_hc_combine_fp8`):
/// applies pre-folded power-of-two per-channel scale `sc {HID}` (in 128-lane `lane256` order) to
/// raw pure-MME `blk_out` before `R'[s] = R[s] + (2 * sigmoid(inj[s])) * (blk * sc)`.
#[allow(clippy::too_many_arguments)]
pub fn append_hc_write_fp8(
    gb: &mut GraphBuilder,
    r_in: TensorId,
    blk_out: TensorId,
    inj: TensorId,
    sc: TensorId,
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
        "gaudium_hc_combine_fp8",
        format!("{apfx}hc_comb"),
        &[r_in, blk_out, inj, sc],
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

/// Fused FP8-scaled Hyper-Connection write-back + next per-stream RMSNorm
/// (`gaudium_hc_comb_norm_fp8`): applies pre-folded power-of-two per-channel scale `sc {HID}` (in
/// 128-lane `lane256` order) to raw pure-MME `blk_out`, then writes `R'` and `hc_norm(R', w)`.
#[allow(clippy::too_many_arguments)]
pub fn append_hc_write_norm_fp8(
    gb: &mut GraphBuilder,
    r_in: TensorId,
    blk_out: TensorId,
    inj: TensorId,
    next_w_norm_name: &str,
    sc: TensorId,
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
        "gaudium_hc_comb_norm_fp8",
        format!("{apfx}hc_comb_norm"),
        &[r_in, blk_out, inj, w_norm, sc],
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
    let one = [Q4StepSlot {
        pfx: String::new(),
        t,
        cursor: slot,
        slot,
        rp_first: None,
        ns,
    }];
    append_ple_sublayer_slots(
        gb,
        r_in,
        pre_qn,
        ple_emb,
        &one,
        wpfx,
        spfx,
        out_name,
        out_persistent,
        hid,
        hc,
        rw,
        ple_dim,
        write_ckpt,
    )
}

/// Multi-slot PLE sublayer: projects packed `ple_emb {ple_dim, total_rows}` and runs
/// `gaudium_ple_gate` + norms once over all `total_rows`, then runs `gaudium_ple_conv` per slot
/// (splitting/concatenating only when `slots.len() > 1` so each slot reads/writes its own
/// `s{j}_L{l}_ps_in/ps_ck/ps_out` state).
#[allow(clippy::too_many_arguments)]
pub fn append_ple_sublayer_slots(
    gb: &mut GraphBuilder,
    r_in: TensorId,
    pre_qn: Option<TensorId>,
    ple_emb: TensorId,
    slots: &[Q4StepSlot],
    wpfx: &str,
    spfx: &str,
    out_name: &str,
    out_persistent: bool,
    hid: u64,
    hc: u64,
    rw: u64,
    ple_dim: u64,
    write_ckpt: bool,
) -> TensorId {
    let t: u64 = slots.iter().map(|s| s.t).sum();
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
    let conv_w = gb.get_or_add_persistent_tensor(
        format!("{wpfx}ple_conv_w"),
        SynDataType::Float,
        &[rw, PLE_CONV_TAPS],
    );
    let flags = u32_params(&[if write_ckpt { 1u32 } else { 0u32 }]);

    if slots.len() == 1 {
        let sl = &slots[0];
        let ssp = format!("{}{spfx}", sl.pfx);
        let ps_in =
            gb.add_persistent_tensor(format!("{ssp}ps_in"), SynDataType::Float, &[rw, hist, sl.ns]);
        let r_out = if out_persistent {
            gb.add_persistent_tensor(out_name, SynDataType::Bf16, &[rw, sl.t])
        } else {
            gb.add_intermediate(out_name, SynDataType::Bf16, &[rw, sl.t])
        };
        let ck_slots = if write_ckpt { sl.t } else { 1 };
        let ps_ck = gb.add_persistent_tensor(
            format!("{ssp}ps_ck"),
            SynDataType::Float,
            &[rw, hist, ck_slots],
        );
        let ps_out =
            gb.add_persistent_tensor(format!("{ssp}ps_out"), SynDataType::Float, &[rw, hist]);
        gb.add_node(
            "gaudium_ple_conv",
            format!("{ssp}ple_conv"),
            &[cn, gv, r_in, ps_in, conv_w, sl.slot],
            &[r_out, ps_ck, ps_out],
            &flags,
        );
        return r_out;
    }

    let widths: Vec<u64> = slots.iter().map(|s| s.t).collect();
    let cns = split_slot_cols(gb, cn, SynDataType::Bf16, rw, &widths, &format!("{spfx}ple_cn_sp"), |j| {
        format!("{}{spfx}ple_cn", slots[j].pfx)
    });
    let gvs = split_slot_cols(gb, gv, SynDataType::Bf16, rw, &widths, &format!("{spfx}ple_gv_sp"), |j| {
        format!("{}{spfx}ple_gv", slots[j].pfx)
    });
    let rins = split_slot_cols(gb, r_in, SynDataType::Bf16, rw, &widths, &format!("{spfx}ple_rin_sp"), |j| {
        format!("{}{spfx}ple_rin", slots[j].pfx)
    });
    let step_replay = q4_step_replays(slots);
    let mut r_outs = Vec::with_capacity(slots.len());
    for (j, sl) in slots.iter().enumerate() {
        let (_, write_ckpt) = q4_slot_state_form(step_replay, write_ckpt, sl);
        let flags = u32_params(&[u32::from(write_ckpt)]);
        let ssp = format!("{}{spfx}", sl.pfx);
        let ps_in =
            gb.add_persistent_tensor(format!("{ssp}ps_in"), SynDataType::Float, &[rw, hist, sl.ns]);
        let r_slot = gb.add_intermediate(format!("{ssp}r_ple"), SynDataType::Bf16, &[rw, sl.t]);
        let ck_slots = if write_ckpt { sl.t } else { 1 };
        let ps_ck = gb.add_persistent_tensor(
            format!("{ssp}ps_ck"),
            SynDataType::Float,
            &[rw, hist, ck_slots],
        );
        let ps_out =
            gb.add_persistent_tensor(format!("{ssp}ps_out"), SynDataType::Float, &[rw, hist]);
        gb.add_node(
            "gaudium_ple_conv",
            format!("{ssp}ple_conv"),
            &[cns[j], gvs[j], rins[j], ps_in, conv_w, sl.slot],
            &[r_slot, ps_ck, ps_out],
            &flags,
        );
        r_outs.push(r_slot);
    }
    if out_persistent {
        let r_out = gb.add_persistent_tensor(out_name, SynDataType::Bf16, &[rw, t]);
        gb.op_concat(format!("{spfx}ple_cat"), &r_outs, r_out, 1);
        r_out
    } else {
        cat_slot_cols(gb, &r_outs, SynDataType::Bf16, &[rw, t], 1, out_name)
    }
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
    let one = [Q4StepSlot {
        pfx: String::new(),
        t,
        cursor: slot,
        slot,
        rp_first: None,
        ns,
    }];
    append_q4_gdn_slots_cal(gb, spec, x, &one, wpfx, spfx, write_ckpt, gdn_fast, false, false)
}

/// Multi-slot Gated DeltaNet sublayer (`gaudium_gdn_f32[v|r]`): runs `W_qkvz`, `W_ba`,
/// `gaudium_gdn_post`, and `W_o` once over all `total_rows`, while splitting conv prep, gate, and
/// recurrence per slot (supporting both checkpointing and `gaudium_gdn_f32r` replay).
#[allow(clippy::too_many_arguments)]
pub fn append_q4_gdn_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    slots: &[Q4StepSlot],
    wpfx: &str,
    spfx: &str,
    write_ckpt: bool,
    gdn_fast: bool,
) -> TensorId {
    append_q4_gdn_slots_cal(gb, spec, x, slots, wpfx, spfx, write_ckpt, gdn_fast, false, false)
}

#[allow(clippy::too_many_arguments)]
fn append_q4_gdn_slots_cal(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    slots: &[Q4StepSlot],
    wpfx: &str,
    spfx: &str,
    write_ckpt: bool,
    gdn_fast: bool,
    keep_cal: bool,
    raw_wo: bool,
) -> TensorId {
    append_q4_gdn_slots_cal_mode(
        gb, spec, x, slots, wpfx, spfx, write_ckpt, gdn_fast, keep_cal, raw_wo, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_q4_gdn_slots_cal_mode(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    slots: &[Q4StepSlot],
    wpfx: &str,
    spfx: &str,
    write_ckpt: bool,
    gdn_fast: bool,
    keep_cal: bool,
    raw_wo: bool,
    direct_prompt: bool,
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
    let t: u64 = slots.iter().map(|s| s.t).sum();
    let replay = q4_step_replays(slots);
    let chunk_slots = gb.chunk_slots();
    let chunk_state = chunk_slots > 0;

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

    let conv_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_w"), SynDataType::Float, &[qkv, 4]);
    let conv_b =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_b"), SynDataType::Float, &[qkv]);
    let a_log = gb.get_or_add_persistent_tensor(format!("{wpfx}A_log"), SynDataType::Float, &[hvp]);
    let dt_bias =
        gb.get_or_add_persistent_tensor(format!("{wpfx}dt_bias"), SynDataType::Float, &[hvp]);
    let norm_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}norm_w"), SynDataType::Float, &[dl]);
    let consumer_wo_fp8 =
        spfx == wpfx && gb.fp8_matrix(&format!("{wpfx}W_o"));
    let use_gdn_post_fp8 = crate::verified::fp8_gdn_post_eligible(
        gb.fp8_weights(),
        consumer_wo_fp8,
        !keep_cal,
        hk,
        hv,
        spec.gdn_k_dim,
        dl,
        16,
        32,
        128,
        128,
        2,
    );

    let core_in = if !direct_prompt
        && !chunk_state
        && slots.len() == 1
        && !replay
        && crate::verified::q4_gdn_chunked_ok(t, Q4_GDN_CHUNK, write_ckpt)
    {
        let core = if keep_cal {
            gb.add_persistent_tensor(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t])
        } else {
            gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t])
        };
        let sl = &slots[0];
        let ssp = format!("{}{spfx}", sl.pfx);
        let ns = sl.ns;
        let cs_in =
            gb.add_persistent_tensor(format!("{ssp}cs_in"), SynDataType::Float, &[qkv, 3, ns]);
        let cs_out =
            gb.add_persistent_tensor(format!("{ssp}cs_out"), SynDataType::Float, &[qkv, 3]);
        let s_in =
            gb.add_persistent_tensor(format!("{ssp}S_in"), SynDataType::Float, &[64, 256, hv, ns]);
        let s_out =
            gb.add_persistent_tensor(format!("{ssp}S_out"), SynDataType::Float, &[64, 256, hv]);
        let c = Q4_GDN_CHUNK;
        let nchk = crate::verified::q4_gdn_chunk_count(t, c);
        let f32t = SynDataType::Float;
        let cs_ckpt = gb.add_intermediate(format!("{ssp}cs_ckpt"), f32t, &[qkv, 3, 1]);
        let y = gb.add_intermediate(format!("{ssp}y"), f32t, &[dl, t, 2 * hk]);
        let q = gb.add_intermediate(format!("{ssp}q"), f32t, &[dl, c, hv, nchk]);
        let k = gb.add_intermediate(format!("{ssp}k"), f32t, &[dl, c, hv, nchk]);
        let v = gb.add_intermediate(format!("{ssp}v"), f32t, &[dl, c, hv, nchk]);
        // bit 5: chunked layout, bit 6: row-parallel build, high 16 bits: chunk size C
        let pf = 32u32 | ((c as u32) << 16) | 64u32;
        gb.add_node(
            "gaudium_gdn_prepa",
            format!("{ssp}gdn_prepa"),
            &[qkvz, conv_w, cs_in, conv_b, sl.slot],
            &[y, v, cs_out, cs_ckpt],
            &u32_params(&[pf]),
        );
        gb.add_node(
            "gaudium_gdn_prepb",
            format!("{ssp}gdn_prepb"),
            &[y],
            &[q, k],
            &u32_params(&[c as u32]),
        );
        let gate = gb.add_intermediate(format!("{ssp}gb"), f32t, &[128, t]);
        gb.add_node(
            "gaudium_gdn_gate",
            format!("{ssp}gdn_gate"),
            &[ba, a_log, dt_bias],
            &[gate],
            &u32_params(&[c as u32]),
        );
        let s0 = gb.add_intermediate(format!("{ssp}mS0"), f32t, &[128, 128, hv, 1]);
        gb.add_node(
            "gaudium_gdn_relayout",
            format!("{ssp}relay_in"),
            &[s_in, sl.slot],
            &[s0],
            &u32_params(&[0u32]),
        );
        let (x_all, s_last) = crate::engine::qwen3::prefill::append_chunk_core(
            gb, &ssp, c, nchk, hv, s0, q, k, v, gate,
        );
        gb.add_node(
            "gaudium_gdn_relayout",
            format!("{ssp}relay_out"),
            &[s_last],
            &[s_out],
            &u32_params(&[1u32]),
        );
        let rn = gb.add_intermediate(format!("{ssp}rn"), f32t, &[64, t, hv]);
        gb.add_node(
            "gaudium_gdn_posta",
            format!("{ssp}gdn_posta"),
            &[x_all],
            &[rn],
            &u32_params(&[c as u32]),
        );
        // Node param bit 30 selects the sigmoid-gate postb build (`GAUDIUM_POSTB_K16R2S_ELF`).
        let postb_param = (c as u32) | if sigmoid { 1u32 << 30 } else { 0u32 };
        gb.add_node(
            "gaudium_gdn_postb",
            format!("{ssp}gdn_postb"),
            &[x_all, qkvz, norm_w, rn],
            &[core],
            &u32_params(&[postb_param]),
        );
        core
    } else {
        let widths: Vec<u64> = slots.iter().map(|s| s.t).collect();
        let (qkvzs, bas) = if slots.len() == 1 {
            (vec![qkvz], vec![ba])
        } else {
            (
                split_slot_cols(gb, qkvz, SynDataType::Bf16, qkvz_dim, &widths, &format!("{spfx}qkvz"), |j| {
                    format!("{}{spfx}qkvz", slots[j].pfx)
                }),
                split_slot_cols(gb, ba, SynDataType::Bf16, ba_dim, &widths, &format!("{spfx}ba"), |j| {
                    format!("{}{spfx}ba", slots[j].pfx)
                }),
            )
        };

        // 1. Every slot's conv prep and gate (replay writes persistent `rpk_out` / `rpg_out`)
        let mut preps = Vec::with_capacity(slots.len());
        for (j, sl) in slots.iter().enumerate() {
            let (replay, write_ckpt) = q4_slot_state_form(replay, write_ckpt, sl);
            let ssp = format!("{}{spfx}", sl.pfx);
            let st = sl.t;
            let ns = sl.ns;
            let cs_in =
                gb.add_persistent_tensor(format!("{ssp}cs_in"), SynDataType::Float, &[qkv, 3, ns]);
            let cs_out =
                gb.add_persistent_tensor(format!("{ssp}cs_out"), SynDataType::Float, &[qkv, 3]);
            let ba_in = [bas[j], a_log, dt_bias];
            if chunk_state && direct_prompt {
                // (the rows of a chunk and head side by side, as the matrix engines take them)
                let f32t = SynDataType::Float;
                let mut rows = |name: &str, rows: u64, heads: u64| gb.add_intermediate(format!("{ssp}{name}"), f32t, &[dl, rows, heads, st / 64]);
                let rows = [rows("kq", 128, hv), rows("kq_key", 128, hk), rows("k_key", 64, hk), rows("v", 64, hv)];
                let prep = [&rows[..], &[cs_out]].concat();
                gb.add_node("gaudium_gdn_prep", format!("{ssp}gdn_prep"), &[qkvzs[j], conv_w, cs_in, conv_b, sl.slot], &prep, &u32_params(&[0u32]));
                let [eg, beta] = ["eg", "beta"].map(|name| gb.add_intermediate(format!("{ssp}{name}"), f32t, &[hvp, st]));
                gb.add_node("gaudium_gdn_gate", format!("{ssp}gdn_gate"), &ba_in, &[eg, beta], &[]);
                preps.push([&rows[..], &[eg, beta]].concat());
                continue;
            }
            let ck_slots = if write_ckpt || replay { st } else { 1 };
            let cs_ckpt = gb.add_persistent_tensor(
                format!("{ssp}cs_ckpt"),
                SynDataType::Float,
                &[qkv, 3, ck_slots],
            );

            let q = gb.add_intermediate(format!("{ssp}q"), SynDataType::Float, &[dl, hv, st]);
            let k = if replay && !chunk_state {
                gb.add_persistent_tensor(format!("{ssp}rpk_out"), SynDataType::Float, &[dl, hv, st])
            } else {
                gb.add_intermediate(format!("{ssp}k"), SynDataType::Float, &[dl, hv, st])
            };
            let v = gb.add_intermediate(format!("{ssp}v"), SynDataType::Float, &[dl, hv, st]);
            // `gaudium_gdn_prep`: bit 1 writes `cs_ckpt`, bit 4 skips `cs_out` (replay writes cs_ckpt
            // only), bit 0 adds `conv_b` (always 0 for Qwen4).
            let prep_flag = u32_params(&[if replay {
                2u32 | 16u32
            } else if write_ckpt {
                2u32
            } else {
                0u32
            }]);
            gb.add_node(
                "gaudium_gdn_prep",
                format!("{ssp}gdn_prep"),
                &[qkvzs[j], conv_w, cs_in, conv_b, sl.slot],
                &[q, k, v, cs_out, cs_ckpt],
                &prep_flag,
            );

            let eg = if replay && !chunk_state {
                gb.add_persistent_tensor(format!("{ssp}rpg_out"), SynDataType::Float, &[hvp, st])
            } else {
                gb.add_intermediate(format!("{ssp}eg"), SynDataType::Float, &[hvp, st])
            };
            let beta = gb.add_intermediate(format!("{ssp}beta"), SynDataType::Float, &[hvp, st]);
            gb.add_node(
                "gaudium_gdn_gate",
                format!("{ssp}gdn_gate"),
                &ba_in,
                &[eg, beta],
                &[],
            );
            preps.push(vec![q, k, v, eg, beta]);
        }

        // 2. Every slot's GDN recurrence (`gaudium_gdn_f32r` for replay, `f32v`/`f32` otherwise, or
        // `gaudium_gdn_grid` in every step of a graph with a chunk state)
        let mut os = Vec::with_capacity(slots.len());
        for (j, sl) in slots.iter().enumerate() {
            let (replay, write_ckpt) = q4_slot_state_form(replay, write_ckpt, sl);
            let ssp = format!("{}{spfx}", sl.pfx);
            let st = sl.t;
            let ns = sl.ns;
            let o = gb.add_intermediate(format!("{ssp}o"), SynDataType::Float, &[dl, hv, st]);
            if chunk_state && direct_prompt {
                // (whole chunks from an even one: they leave no rows, and hand the state on)
                let f32t = SynDataType::Float;
                let state = ["gs_in", "gs_out"].map(|side| gb.add_persistent_tensor(format!("{ssp}{side}"), f32t, &[dl, spec.gdn_k_dim, hv]));
                let tile = crate::engine::direct_gdn::Tile::new(hk as u32, (hv / hk) as u32, st as u32).expect("a wide tile holds whole chunks");
                let work = gb.add_intermediate(format!("{ssp}gw"), f32t, &[dl, tile.work_bytes() / (4 * dl)]);
                gb.add_node("gaudium_gdn_chunks", format!("{ssp}gdn"), &[&preps[j][..], &[state[0]]].concat(), &[state[1], o, work], &[]);
                os.push(o);
                continue;
            }
            let &[q, k, v, eg, beta] = &preps[j][..] else { unreachable!("the rows of a step") };
            if chunk_state {
                let word = match sl.rp_first {
                    Some(word) => word,
                    None => {
                        let name = if sl.pfx.is_empty() { "sp_rp_first".into() } else { format!("{}rp_first", sl.pfx) };
                        gb.get_or_add_persistent_tensor(name, SynDataType::Int32, &[1])
                    }
                };
                let f32t = SynDataType::Float;
                let state = gb.add_persistent_tensor(format!("{ssp}gs"), f32t, &[dl, spec.gdn_k_dim, hv, chunk_slots]);
                let keys = gb.add_persistent_tensor(format!("{ssp}gk"), f32t, &[64, 256, hk, chunk_slots]);
                let rows = gb.add_persistent_tensor(format!("{ssp}gd"), f32t, &[64, 192, hv, chunk_slots]);
                gb.add_node(
                    "gaudium_gdn_grid",
                    format!("{ssp}gdn"),
                    &[q, k, v, eg, beta, sl.cursor, word],
                    &[state, keys, rows, o],
                    &[],
                );
            } else if replay {
                let rp_first = sl.rp_first.expect("replay slot requires rp_first");
                let s_in =
                    gb.add_persistent_tensor(format!("{ssp}S_in"), SynDataType::Float, &[64, 256, hv]);
                let s_base = gb.add_persistent_tensor(
                    format!("{ssp}S_base"),
                    SynDataType::Float,
                    &[64, 256, hv],
                );
                let rpk_in = gb.add_persistent_tensor(
                    format!("{ssp}rpk_in"),
                    SynDataType::Float,
                    &[dl, hv, ns],
                );
                let rpd_in = gb.add_persistent_tensor(
                    format!("{ssp}rpd_in"),
                    SynDataType::Float,
                    &[64, 8, hv, ns],
                );
                let rpg_in = gb.add_persistent_tensor(
                    format!("{ssp}rpg_in"),
                    SynDataType::Float,
                    &[hvp, ns],
                );
                let rpd_out = gb.add_persistent_tensor(
                    format!("{ssp}rpd_out"),
                    SynDataType::Float,
                    &[64, 8, hv, st],
                );
                gb.add_node(
                    "gaudium_gdn_f32r",
                    format!("{ssp}gdn"),
                    &[
                        s_in,
                        q,
                        k,
                        v,
                        eg,
                        beta,
                        rpk_in,
                        rpd_in,
                        rpg_in,
                        sl.slot,
                        sl.cursor,
                        rp_first,
                    ],
                    &[o, s_base, rpd_out],
                    &u32_params(&[0u32]),
                );
            } else {
                let ck_slots = if write_ckpt { st } else { 1 };
                let s_in = gb.add_persistent_tensor(
                    format!("{ssp}S_in"),
                    SynDataType::Float,
                    &[64, 256, hv, ns],
                );
                let s_out = gb.add_persistent_tensor(
                    format!("{ssp}S_out"),
                    SynDataType::Float,
                    &[64, 256, hv],
                );
                let s_ckpt = gb.add_persistent_tensor(
                    format!("{ssp}S_ckpt"),
                    SynDataType::Float,
                    &[64, 256, hv, ck_slots],
                );
                let ck_flag = u32_params(&[if write_ckpt { 1u32 } else { 0u32 }]);
                let gdn_op = if gdn_fast && st <= 32 {
                    "gaudium_gdn_f32v"
                } else {
                    "gaudium_gdn_f32"
                };
                gb.add_node(
                    gdn_op,
                    format!("{ssp}gdn"),
                    &[s_in, q, k, v, eg, beta, sl.slot],
                    &[o, s_out, s_ckpt],
                    &ck_flag,
                );
            }
            os.push(o);
        }

        // 3. Per-head output norm/gate (`K16R2S` sigmoid on bit 10) + W_o once across all `t` rows
        let o_all = if slots.len() == 1 {
            os[0]
        } else {
            cat_slot_cols(
                gb,
                &os,
                SynDataType::Float,
                &[dl, hv, t],
                2,
                &format!("{spfx}o_cat"),
            )
        };
        // Flag bit 10 (1024) selects the sigmoid-gate K<hk>R<rep>S build in gdn_glue.cpp.
        let post_flag = u32_params(&[if sigmoid { 1u32 << 10 } else { 0u32 }]);
        if use_gdn_post_fp8 {
            let core_cs = gb.get_or_add_persistent_tensor(
                format!("{wpfx}core_cs"),
                SynDataType::Float,
                &[1],
            );
            let core_xq =
                gb.add_intermediate(format!("{spfx}core_xq"), SynDataType::Fp8_143, &[hv * dl, t]);
            gb.add_node(
                "gaudium_gdn_post_fp8",
                format!("{spfx}gdn_post"),
                &[o_all, qkvz, norm_w, core_cs],
                &[core_xq],
                &post_flag,
            );
            core_xq
        } else {
            let core = if keep_cal {
                gb.add_persistent_tensor(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t])
            } else {
                gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t])
            };
            gb.add_node(
                "gaudium_gdn_post",
                format!("{spfx}gdn_post"),
                &[o_all, qkvz, norm_w],
                &[core],
                &post_flag,
            );
            core
        }
    };

    if raw_wo {
        crate::engine::fp8_graph::add_linear_fp8_raw_interm(
            gb,
            core_in,
            &format!("{wpfx}W_o"),
            hv * dl,
            hid,
            t,
            &format!("{spfx}attn"),
        )
    } else {
        add_linear_bf16_interm(
            gb,
            core_in,
            &format!("{wpfx}W_o"),
            hv * dl,
            hid,
            t,
            &format!("{spfx}attn"),
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn append_q4_qsa_slots_cal(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    slots: &[Q4StepSlot],
    rope_c: TensorId,
    rope_s: TensorId,
    wpfx: &str,
    spfx: &str,
    nch: u64,
    lmax: u64,
    plan: QsaPlan,
    chunked_qsa: bool,
    keep_cal: bool,
    raw_wo: bool,
) -> TensorId {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = crate::core::qwen4::attn_group(nh, nkv);
    let qg_dim = spec.qg_dim();
    let kvd = spec.kv_dim();
    let iqk_dim = crate::core::qwen4::qsa_proj_dim(
        q4.indexer_n_heads,
        q4.indexer_kv_heads,
        q4.indexer_head_dim,
    )
    .expect("QSA indexer dims are checked at load");
    let id = q4.indexer_head_dim;
    let act_ctx = q4_active_ctx(nch, lmax);
    let nb = crate::core::qwen4::qsa_partition(act_ctx, q4.indexer_compress_ratio).0;
    let cache_b = nkv * nch;
    let total_t: u64 = slots.iter().map(|s| s.t).sum();

    // 1. Q+gate, K, V, and indexer QK projections once across all slots
    let qg = add_linear_bf16_interm(
        gb,
        x,
        &format!("{wpfx}W_qg"),
        hid,
        qg_dim,
        total_t,
        &format!("{spfx}qg"),
    );
    let k = add_linear_bf16_interm(
        gb,
        x,
        &format!("{wpfx}W_k"),
        hid,
        kvd,
        total_t,
        &format!("{spfx}k"),
    );
    let v = add_linear_bf16_interm(
        gb,
        x,
        &format!("{wpfx}W_v"),
        hid,
        kvd,
        total_t,
        &format!("{spfx}v"),
    );
    let iqk = add_linear_bf16_interm(
        gb,
        x,
        &format!("{wpfx}W_iqk"),
        hid,
        iqk_dim,
        total_t,
        &format!("{spfx}iqk"),
    );

    let qn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}qn_w"), SynDataType::Float, &[dh]);
    let kn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}kn_w"), SynDataType::Float, &[dh]);
    let iqn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}iqn_w"), SynDataType::Float, &[id]);
    let ikn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}ikn_w"), SynDataType::Float, &[id]);

    let widths: Vec<u64> = slots.iter().map(|s| s.t).collect();
    let (qgs, ks, vs, iqks) = if slots.len() == 1 {
        (vec![qg], vec![k], vec![v], vec![iqk])
    } else {
        (
            split_slot_cols(gb, qg, SynDataType::Bf16, qg_dim, &widths, &format!("{spfx}qg"), |j| {
                format!("{}{spfx}qg", slots[j].pfx)
            }),
            split_slot_cols(gb, k, SynDataType::Bf16, kvd, &widths, &format!("{spfx}k"), |j| {
                format!("{}{spfx}k", slots[j].pfx)
            }),
            split_slot_cols(gb, v, SynDataType::Bf16, kvd, &widths, &format!("{spfx}v"), |j| {
                format!("{}{spfx}v", slots[j].pfx)
            }),
            split_slot_cols(gb, iqk, SynDataType::Bf16, iqk_dim, &widths, &format!("{spfx}iqk"), |j| {
                format!("{}{spfx}iqk", slots[j].pfx)
            }),
        )
    };

    let consumer_wo_fp8 =
        spfx == wpfx && gb.fp8_matrix(&format!("{wpfx}W_o"));
    let use_attn_post_fp8 = crate::verified::fp8_attn_post_eligible(
        gb.fp8_weights(),
        consumer_wo_fp8,
        !keep_cal,
        dh,
        nkv,
        nh,
        256,
        2,
        16,
    );
    let core_cs = use_attn_post_fp8.then(|| {
        gb.get_or_add_persistent_tensor(format!("{wpfx}core_cs"), SynDataType::Float, &[1])
    });

    let zero_coff = u32_params(&[0u32]);
    let mut cores = Vec::with_capacity(slots.len());
    for (j, sl) in slots.iter().enumerate() {
        let ssp = format!("{}{spfx}", sl.pfx);
        let st = sl.t;

        // 2. Attention prep with compact Q (`qb` has nch = 1 while kcache/vcache hold nch chunks)
        let qb_rows = qsa_qb_rows(gq, st);
        let qb = gb.add_intermediate(format!("{ssp}qb"), SynDataType::Bf16, &[dh, qb_rows, nkv]);
        let kcache = gb.add_persistent_tensor(
            format!("{ssp}kcache"),
            SynDataType::Bf16,
            &[dh, KV_CHUNK, cache_b],
        );
        let vcache = gb.add_persistent_tensor(
            format!("{ssp}vcache"),
            SynDataType::Bf16,
            &[dh, KV_CHUNK, cache_b],
        );
        gb.mark_kept(kcache);
        gb.mark_kept(vcache);
        gb.add_node(
            "gaudium_attn_prep",
            format!("{ssp}attn_prep"),
            &[qgs[j], ks[j], vs[j], qn_w, kn_w, rope_c, rope_s, sl.cursor],
            &[qb, kcache, vcache],
            &zero_coff,
        );

        // 3. QSA indexer prep sized to active chunks `act_ctx`
        let qi_cols = qsa_span_cols(q4.indexer_n_heads, st);
        let qi = gb.add_intermediate(format!("{ssp}qi"), SynDataType::Bf16, &[id, qi_cols]);
        let ikcache =
            gb.add_persistent_tensor(format!("{ssp}ikcache"), SynDataType::Bf16, &[id, act_ctx]);
        let ibcache =
            gb.add_persistent_tensor(format!("{ssp}ibcache"), SynDataType::Bf16, &[id, nb]);
        gb.mark_kept(ikcache);
        gb.mark_kept(ibcache);
        gb.add_node(
            "gaudium_qsa_prep",
            format!("{ssp}qsa_prep"),
            &[iqks[j], iqn_w, ikn_w, rope_c, rope_s, sl.cursor],
            &[qi, ikcache, ibcache],
            &zero_coff,
        );

        // 4..12. Chunked masked QSA core (prefill <= Q4_QSA_CHUNKED_MAX_CHUNKS) or gathered QSA core.
        if chunked_qsa && slots.len() == 1 {
            return append_q4_qsa_chunked_core_cal(
                gb,
                spec,
                qb,
                qi,
                qgs[j],
                kcache,
                vcache,
                ibcache,
                sl.cursor,
                wpfx,
                &ssp,
                st,
                nch,
                act_ctx,
                keep_cal,
                core_cs,
                raw_wo,
            );
        }
        cores.push(append_q4_qsa_core_pre_wo_cal(
            gb, spec, qb, qi, qgs[j], kcache, vcache, ibcache, sl.cursor, 0, &ssp, st, nch, lmax,
            plan, keep_cal, core_cs,
        ));
    }

    let core_all = if slots.len() == 1 {
        cores[0]
    } else if core_cs.is_some() {
        cat_slot_cols(
            gb,
            &cores,
            SynDataType::Fp8_143,
            &[nh * dh, total_t],
            1,
            &format!("{spfx}core_xq"),
        )
    } else {
        // FP8 graphs derive static cast sites `<site>_cs`/`<site>_sa` from the W_o input's tensor
        // name (`L{l}_core`); BF16 keeps `core_cat` so cached BF16 fingerprints remain unchanged.
        let core_name = if gb.fp8_matrix(&format!("{wpfx}W_o")) {
            format!("{spfx}core")
        } else {
            format!("{spfx}core_cat")
        };
        cat_slot_cols(
            gb,
            &cores,
            SynDataType::Bf16,
            &[nh * dh, total_t],
            1,
            &core_name,
        )
    };
    if raw_wo {
        crate::engine::fp8_graph::add_linear_fp8_raw_interm(
            gb,
            core_all,
            &format!("{wpfx}W_o"),
            nh * dh,
            hid,
            total_t,
            &format!("{spfx}attn"),
        )
    } else {
        add_linear_bf16_interm(
            gb,
            core_all,
            &format!("{wpfx}W_o"),
            nh * dh,
            hid,
            total_t,
            &format!("{spfx}attn"),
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
    fp8_cs: Option<TensorId>,
    raw_wo: bool,
) -> TensorId {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = crate::core::qwen4::attn_group(nh, nkv);
    let r = qsa_qb_rows(gq, t);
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
        // `qfull`: the rows that see no more positions run dense and read no mask. It is the
        // selection's own rule (`gaudium_qsa_select` writes no mask for a row whose complete
        // blocks fit the budget's), not the budget: the rows just past the budget hold the
        // budget's blocks and a tail, and their mask words are never written.
        let qfull =
            crate::core::qwen4::qsa_dense_limit(q4.indexer_budget, q4.indexer_compress_ratio);
        gb.add_node(
            "gaudium_attn_softmax_chunk",
            format!("{cp}qsa_soft"),
            &[sc, cursor, qsel],
            &[pg, stg],
            &u32_params(&[t as u32, 1u32, 0u32, 0u32, 1u32, pbase, qfull as u32]),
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

    // 12. Output gate (`* sigmoid(gate)`) -> core[_xq] {NH*DH, T} -> W_o -> attn {H, T}
    let core_in = if let Some(cs) = fp8_cs {
        let core_xq =
            gb.add_intermediate(format!("{spfx}core_xq"), SynDataType::Fp8_143, &[nh * dh, t]);
        gb.add_node(
            "gaudium_attn_post_f32_fp8",
            format!("{spfx}attn_post"),
            &[ao, qg, cs],
            &[core_xq],
            &[],
        );
        core_xq
    } else {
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
        core
    };
    if raw_wo {
        crate::engine::fp8_graph::add_linear_fp8_raw_interm(
            gb,
            core_in,
            &format!("{wpfx}W_o"),
            nh * dh,
            hid,
            t,
            &format!("{spfx}attn"),
        )
    } else {
        add_linear_bf16_interm(
            gb,
            core_in,
            &format!("{wpfx}W_o"),
            nh * dh,
            hid,
            t,
            &format!("{spfx}attn"),
        )
    }
}

/// `(off, w)` of each serialized gathered-QSA sub-tile span of a `t`-row tile cut into sub-tiles
/// of at most `sub_t` rows (`verified::q4_qsa_gather_span`: each span takes at least one row, at
/// most `sub_t`, and ends inside the tile, so the spans partition `[0, t)`).
pub(super) fn qsa_gather_spans(t: u64, sub_t: u64) -> Vec<(u64, u64)> {
    let mut spans = Vec::new();
    let mut off = 0u64;
    while off < t {
        let w = qsa_gather_span(t, sub_t, off);
        spans.push((off, w));
        off += w;
    }
    spans
}

/// Gathered QSA sparse attention core starting from prepped queries (`qb`, `qi`), output gate
/// (`qg`), and caches (`kcache`, `vcache`, `ibcache`) at `cursor + coff` (`coff` is signed `i32`
/// bit-cast to `u32`, e.g. `0` for in-place passes or `u32::MAX` (`-1`) for the accepted row of
/// an MTP catch-up anchored at `cursor_out`). Emits `core {nh*dh, t}` before `W_o`.
#[allow(clippy::too_many_arguments)]
pub(super) fn append_q4_qsa_core_pre_wo(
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
    spfx: &str,
    t: u64,
    nch: u64,
    lmax: u64,
) -> TensorId {
    append_q4_qsa_core_pre_wo_cal(
        gb, spec, qb, qi, qg, kcache, vcache, ibcache, cursor, coff, spfx, t, nch, lmax,
        QsaPlan::Unsplit, false, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_q4_qsa_core_pre_wo_cal(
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
    spfx: &str,
    t: u64,
    nch: u64,
    lmax: u64,
    plan: QsaPlan,
    keep_cal: bool,
    fp8_cs: Option<TensorId>,
) -> TensorId {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = crate::core::qwen4::attn_group(nh, nkv);
    let nblk = crate::core::qwen4::qsa_partition(q4.indexer_budget, q4.indexer_compress_ratio).0;
    let g_slots = qsa_gather_slots_checked(nblk).expect("QSA gather slots overflow");
    let act_ctx = q4_active_ctx(nch, lmax);
    let nb = crate::core::qwen4::qsa_partition(act_ctx, q4.indexer_compress_ratio).0;
    let nw = act_ctx.div_ceil(2048);
    let nbw = nb.div_ceil(2048);
    let sub_t = match plan {
        QsaPlan::Planned(plan_ctx) => qsa_gather_subtile_rows(spec, t, act_ctx, plan_ctx),
        QsaPlan::Unsplit => {
            let sub_t = qsa_gather_subtile_rows(spec, t, act_ctx, act_ctx);
            if sub_t < t {
                gb.fail(format!(
                    "qwen4: a {t}-row step graph at context {act_ctx} needs gathered-QSA sub-tiles of {sub_t} rows, but no planned workspace bounds them"
                ));
            }
            sub_t
        }
        QsaPlan::Whole => t,
    };
    if sub_t >= t {
        return append_q4_qsa_core_block(
            gb, spec, qb, qi, qg, kcache, vcache, ibcache, cursor, coff, spfx, t, nblk, g_slots,
            nb, nw, nbw, keep_cal, fp8_cs, None,
        )
        .0;
    }

    // Subdivide only the gathered-QSA core into serialized sub-tiles of at most `sub_t` rows so
    // the outer tile (MoE, GDN, PLE, Q/K/V/O projections) stays wide while Synapse reuses one
    // sub-tile's gather/indexer workspace across all sub-tiles via control dependencies.
    let spans = qsa_gather_spans(t, sub_t);
    let id = q4.indexer_head_dim;
    let inh = q4.indexer_n_heads;
    let qg_dim = spec.qg_dim();

    let qi_parts: Vec<TensorId> = spans
        .iter()
        .enumerate()
        .map(|(s, &(_, w))| {
            // `qi` is row-outer (column `inh*r + i`): the span is a contiguous column range.
            let cols = qsa_span_cols(inh, w);
            gb.add_intermediate(format!("{spfx}gs{s}_qi"), SynDataType::Bf16, &[id, cols])
        })
        .collect();
    gb.op_split(format!("{spfx}gs_qi_sp"), qi, &qi_parts, 1);

    let qg_parts: Vec<TensorId> = spans
        .iter()
        .enumerate()
        .map(|(s, &(_, w))| {
            let cols = qsa_span_cols(1, w);
            gb.add_intermediate(format!("{spfx}gs{s}_qg"), SynDataType::Bf16, &[qg_dim, cols])
        })
        .collect();
    gb.op_split(format!("{spfx}gs_qg_sp"), qg, &qg_parts, 1);

    // `qb {dh, gq*t, nkv}` is head-outer (`verified::q4_qsa_qb_row`: row `h*t + r`). The
    // verified view `{dh, inner, outer, nkv}` (`q4_qsa_qb_view_*`) puts the tile rows on axis 1,
    // so splitting that axis and viewing each `{dh, w-inner, outer, nkv}` part as
    // `{dh, gq*w, nkv}` puts parent row `qsa_qb_row(t, off, h, r)` at sub-tile row
    // `qsa_qb_row(w, 0, h, r)` (`q4_qsa_qb_view_row`, `q4_qsa_qb_view_part_row`); a contiguous
    // dim-1 split of the 3-D block would mix heads.
    const QB_VIEW_ROW_AXIS: u32 = 1;
    let (inner, outer) = qsa_qb_view(gq, t);
    let qb4 =
        gb.add_intermediate(format!("{spfx}gs_qb4"), SynDataType::Bf16, &[dh, inner, outer, nkv]);
    gb.op_reshape(format!("{spfx}gs_qb_r4"), qb, qb4);
    let qb4_parts: Vec<TensorId> = spans
        .iter()
        .enumerate()
        .map(|(s, &(_, w))| {
            let (inner, outer) = qsa_qb_view(gq, w);
            gb.add_intermediate(
                format!("{spfx}gs{s}_qb4"),
                SynDataType::Bf16,
                &[dh, inner, outer, nkv],
            )
        })
        .collect();
    gb.op_split(format!("{spfx}gs_qb_sp"), qb4, &qb4_parts, QB_VIEW_ROW_AXIS);
    let qb_parts: Vec<TensorId> = spans
        .iter()
        .enumerate()
        .zip(&qb4_parts)
        .map(|((s, &(_, w)), &p4)| {
            let rows = qsa_qb_rows(gq, w);
            let p3 =
                gb.add_intermediate(format!("{spfx}gs{s}_qb"), SynDataType::Bf16, &[dh, rows, nkv]);
            gb.op_reshape(format!("{spfx}gs{s}_qb_r3"), p4, p3);
            p3
        })
        .collect();

    let mut core_parts = Vec::with_capacity(spans.len());
    let mut prev_end = None;
    for (s, &(row_off, w)) in spans.iter().enumerate() {
        let sub_spfx = format!("{spfx}gs{s}_");
        let sub_coff = qsa_shift_coff(coff, row_off).unwrap_or_else(|e| {
            gb.fail(e);
            coff
        });
        let (core_s, end_node) = append_q4_qsa_core_block(
            gb,
            spec,
            qb_parts[s],
            qi_parts[s],
            qg_parts[s],
            kcache,
            vcache,
            ibcache,
            cursor,
            sub_coff,
            &sub_spfx,
            w,
            nblk,
            g_slots,
            nb,
            nw,
            nbw,
            false,
            fp8_cs,
            prev_end,
        );
        prev_end = Some(end_node);
        core_parts.push(core_s);
    }

    let core = if fp8_cs.is_some() {
        gb.add_intermediate(format!("{spfx}core_xq"), SynDataType::Fp8_143, &[nh * dh, t])
    } else if keep_cal {
        gb.add_persistent_tensor(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, t])
    } else {
        gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, t])
    };
    gb.op_concat(format!("{spfx}gs_core_cat"), &core_parts, core, 1);
    core
}

#[allow(clippy::too_many_arguments)]
fn append_q4_qsa_core_block(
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
    spfx: &str,
    t: u64,
    nblk: u64,
    g_slots: u64,
    nb: u64,
    nw: u64,
    nbw: u64,
    keep_cal: bool,
    fp8_cs: Option<TensorId>,
    prev_end: Option<NodeId>,
) -> (TensorId, NodeId) {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = crate::core::qwen4::attn_group(nh, nkv);
    let bt = nkv * t;

    // 4. Indexer block scores: isc {NB, 4T} = qi {128, 4T} @ ibcache^T {NB, 128}
    let isc = gb.add_intermediate(
        format!("{spfx}isc"),
        SynDataType::Float,
        &[nb, q4.indexer_n_heads * t],
    );
    let dot_node = gb.op_gemm(format!("{spfx}qsa_dot"), qi, ibcache, isc, false, true);
    if let Some(prev) = prev_end {
        // Serialize sub-tiles so Synapse reuses one sub-tile's gather/indexer workspace across all
        // sub-tiles; placed between real compute nodes (attn_post -> qsa_dot).
        gb.add_dependency(prev, dot_node);
    }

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

    // 12. Output gate (`* sigmoid(gate)`) -> core[_xq] {NH*DH, T}
    if let Some(cs) = fp8_cs {
        let core_xq =
            gb.add_intermediate(format!("{spfx}core_xq"), SynDataType::Fp8_143, &[nh * dh, t]);
        let post_node = gb.add_node(
            "gaudium_attn_post_f32_fp8",
            format!("{spfx}attn_post"),
            &[ao, qg, cs],
            &[core_xq],
            &[],
        );
        return (core_xq, post_node);
    }
    let core = if keep_cal {
        gb.add_persistent_tensor(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, t])
    } else {
        gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, t])
    };
    let post_node = gb.add_node(
        "gaudium_attn_post_f32",
        format!("{spfx}attn_post"),
        &[ao, qg],
        &[core],
        &[],
    );
    (core, post_node)
}

/// [`append_q4_qsa_core_pre_wo`] followed by `W_o` -> `attn {H, t}`.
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
    nch: u64,
    lmax: u64,
) -> TensorId {
    let core = append_q4_qsa_core_pre_wo(
        gb, spec, qb, qi, qg, kcache, vcache, ibcache, cursor, coff, spfx, t, nch, lmax,
    );
    add_linear_bf16_interm(
        gb,
        core,
        &format!("{wpfx}W_o"),
        spec.n_heads * spec.head_dim,
        spec.hidden,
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
    plan: QsaPlan,
    ns: u64,
    write_ckpt: bool,
    gdn_fast: bool,
    routed_group: u64,
    chunked_qsa: bool,
    keep_cal: bool,
) -> (TensorId, Option<TensorId>) {
    let one = [Q4StepSlot {
        pfx: String::new(),
        t,
        cursor,
        slot,
        rp_first: None,
        ns,
    }];
    append_q4_decoder_slots(
        gb,
        spec,
        r_in,
        pre_xn,
        next_norm,
        is_full_attn,
        rope_c,
        rope_s,
        &one,
        wpfx,
        spfx,
        out_name,
        out_persistent,
        nch,
        lmax,
        plan,
        write_ckpt,
        gdn_fast,
        routed_group,
        chunked_qsa,
        keep_cal,
    )
}

/// Multi-slot Qwen4 decoder layer: HC read/write and routed MoE run once across `total_rows`,
/// while QSA or GDN splits/concatenates per slot only when `slots.len() > 1`.
#[allow(clippy::too_many_arguments)]
fn append_q4_decoder_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    r_in: TensorId,
    pre_xn: Option<TensorId>,
    next_norm: Option<(&str, &str)>,
    is_full_attn: bool,
    rope_c: TensorId,
    rope_s: TensorId,
    slots: &[Q4StepSlot],
    wpfx: &str,
    spfx: &str,
    out_name: &str,
    out_persistent: bool,
    nch: u64,
    lmax: u64,
    plan: QsaPlan,
    write_ckpt: bool,
    gdn_fast: bool,
    routed_group: u64,
    chunked_qsa: bool,
    keep_cal: bool,
) -> (TensorId, Option<TensorId>) {
    append_q4_decoder_slots_mode(
        gb,
        spec,
        r_in,
        pre_xn,
        next_norm,
        is_full_attn,
        rope_c,
        rope_s,
        slots,
        wpfx,
        spfx,
        out_name,
        out_persistent,
        nch,
        lmax,
        plan,
        write_ckpt,
        gdn_fast,
        routed_group,
        chunked_qsa,
        keep_cal,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_q4_decoder_slots_mode(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    r_in: TensorId,
    pre_xn: Option<TensorId>,
    next_norm: Option<(&str, &str)>,
    is_full_attn: bool,
    rope_c: TensorId,
    rope_s: TensorId,
    slots: &[Q4StepSlot],
    wpfx: &str,
    spfx: &str,
    out_name: &str,
    out_persistent: bool,
    nch: u64,
    lmax: u64,
    plan: QsaPlan,
    write_ckpt: bool,
    gdn_fast: bool,
    routed_group: u64,
    chunked_qsa: bool,
    keep_cal: bool,
    direct_prompt: Option<DirectGrouped>,
) -> (TensorId, Option<TensorId>) {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let rw = hc_width(hc, hid);
    let t: u64 = slots.iter().map(|s| s.t).sum();
    let fuse_hc = hc_comb_norm_ok(hid, hc) && (t <= 64 || direct_prompt.is_some());
    let layer_node_start = gb.node_count();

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
    let consumer_wo_fp8 =
        spfx == wpfx && gb.fp8_matrix(&format!("{wpfx}W_o"));
    let fuse_wo_scale = crate::engine::fp8_graph::fp8_hc_combine_eligible(
        gb.fp8_weights(),
        consumer_wo_fp8,
        !keep_cal,
        hid,
        256,
        hc,
        HC_COMB_NORM_MAX_STREAMS,
    );
    let attn_out = if is_full_attn {
        append_q4_qsa_slots_cal(
            gb,
            spec,
            x_attn,
            slots,
            rope_c,
            rope_s,
            wpfx,
            spfx,
            nch,
            lmax,
            plan,
            chunked_qsa,
            keep_cal,
            fuse_wo_scale,
        )
    } else {
        append_q4_gdn_slots_cal_mode(
            gb,
            spec,
            x_attn,
            slots,
            wpfx,
            spfx,
            write_ckpt,
            gdn_fast,
            keep_cal,
            fuse_wo_scale,
            direct_prompt.is_some(),
        )
    };
    let (r_mid, mhc_xn) = if fuse_wo_scale {
        let wo_eff =
            gb.get_or_add_persistent_tensor(format!("{wpfx}W_o_eff"), SynDataType::Float, &[hid]);
        if fuse_hc {
            let (rm, xn) = append_hc_write_norm_fp8(
                gb,
                r_in,
                attn_out,
                inj_attn.expect("attn HC combine"),
                &format!("{wpfx}mhc_norm_w"),
                wo_eff,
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
            let rm = append_hc_write_fp8(
                gb,
                r_in,
                attn_out,
                inj_attn.expect("attn HC combine"),
                wo_eff,
                &format!("{spfx}ahc_"),
                &format!("{spfx}r_mid"),
                false,
                rw,
                t,
            );
            (rm, None)
        }
    } else if fuse_hc {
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
    // TODO(rusty-bends-overhaul): separate dense vs routed-expert FP8 in q4_routed_moe_mode
    let kept = spec.at_experts_of(wpfx);
    let experts_fp8 = (gb.fp8_weights() || spec.fp8_moe_experts) && matches!(kept, std::borrow::Cow::Borrowed(_));
    let spec: &ModelSpec = &kept;
    let moe_mode = crate::verified::q4_routed_moe_mode(
        spec.moe_routed,
        experts_fp8,
        keep_cal,
        wpfx.starts_with('L'),
    );
    let mlp_out = if let Some(grouped) = direct_prompt {
        crate::engine::moe::append_moe_sublayer_direct_grouped(
            gb,
            spec,
            x_mlp,
            wpfx,
            spfx,
            grouped,
            routed_group,
            moe_mode,
            Some(layer_node_start),
        )
    } else {
        append_moe_sublayer_with(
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
            Some(layer_node_start),
        )
    };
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

/// Materialize a packed embedding for the following PLE graph on the same stream.
pub(super) fn ple_gather_graph(
    slots: u64,
    heads: u64,
    t: u64,
    hashes: &[(String, String)],
) -> GraphBuilder {
    let mut g = GraphBuilder::new(format!("g_q4_ple_T{t}_H{heads}_S{slots}_gather"));
    for (k, h) in hashes {
        g.record_kernel_elf_hash(k, h);
    }
    // TODO(rusty-bends-overhaul): the final dimension is the row coordinate; its
    // extended AGU product reaches rows beyond a 32-bit byte displacement.
    let table = g.add_persistent_tensor("table", SynDataType::Bf16, &[128, slots]);
    let host = g.add_persistent_tensor("host", SynDataType::Bf16, &[128 * heads, t]);
    let idx = g.add_persistent_tensor("idx", SynDataType::Int32, &[heads, t]);
    let out = g.add_persistent_tensor("out", SynDataType::Bf16, &[128 * heads, t]);
    g.add_node(
        "gaudium_ple_gather",
        "gather",
        &[table, host, idx],
        &[out],
        &[],
    );
    g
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
    build_q4_prefill_gdn_layer_graph_mode(spec, t, keep_cal, false, elf_hashes)
}

/// [`build_q4_prefill_gdn_layer_graph_with`] with optional Wave MME routed-MoE lowering (`mme_wave`).
pub fn build_q4_prefill_gdn_layer_graph_mode(
    spec: &ModelSpec,
    t: u64,
    keep_cal: bool,
    mme_wave: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let rw = hc_stream_width(spec);
    let tag = if spec.fp8_weights {
        "_fp8"
    } else if spec.fp8_moe_experts {
        "_hfp8"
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
    let mme_wave =
        mme_wave && crate::engine::mme_moe::mme_wave_eligible(spec, true, keep_cal, t);
    let wave_tag = if mme_wave { "_mmew" } else { "" };
    let mut gb = GraphBuilder::new(format!("g_q4_pf_gdn{mme_tag}_T{t}{tag}{wave_tag}"));
    gb.set_fp8_weights(spec.fp8_weights);
    gb.set_mme_wave(mme_wave);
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
        QsaPlan::Unsplit,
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

/// [`build_q4_prefill_qsa_layer_graph`] with optional FP8 calibration site persistence (`keep_cal`),
/// for the graph the shared workspace is planned with (its own active context is the plan's).
pub fn build_q4_prefill_qsa_layer_graph_with(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    keep_cal: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let plan_ctx = q4_active_ctx(nch, lmax);
    build_q4_prefill_qsa_layer_graph_planned(spec, t, lmax, nch, plan_ctx, keep_cal, elf_hashes)
}

/// [`build_q4_prefill_qsa_layer_graph_with`] for an active-chunk bucket of a build whose sealed
/// shared workspace was planned with the gathered-QSA graph at active context `plan_ctx`
/// (`q4_active_ctx(nch, lmax)` of the engine): a gathered-QSA core sizes its sub-tiles from at
/// least the planned graph's per-row bytes (`verified::q4_qsa_gather_plan_row_bytes`), so a
/// bucket compiled after sealing never needs wider sub-tiles than the planned graph.
pub fn build_q4_prefill_qsa_layer_graph_planned(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    plan_ctx: u64,
    keep_cal: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_q4_prefill_qsa_layer_graph_mode(spec, t, lmax, nch, plan_ctx, keep_cal, false, elf_hashes)
}

/// [`build_q4_prefill_qsa_layer_graph_planned`] with optional Wave MME routed-MoE lowering (`mme_wave`).
#[allow(clippy::too_many_arguments)]
pub fn build_q4_prefill_qsa_layer_graph_mode(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    plan_ctx: u64,
    keep_cal: bool,
    mme_wave: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let rw = hc_stream_width(spec);
    let chunked_qsa = crate::verified::q4_qsa_use_chunked(nch, Q4_QSA_CHUNKED_MAX_CHUNKS);
    let qsa_tag = if chunked_qsa { "_qchk" } else { "" };
    let tag = if spec.fp8_weights {
        "_fp8"
    } else if spec.fp8_moe_experts {
        "_hfp8"
    } else if keep_cal {
        "_cal"
    } else {
        ""
    };
    let mme_wave =
        mme_wave && crate::engine::mme_moe::mme_wave_eligible(spec, true, keep_cal, t);
    let wave_tag = if mme_wave { "_mmew" } else { "" };
    let mut gb = GraphBuilder::new(format!("g_q4_pf_qsa{qsa_tag}_T{t}_C{nch}{tag}{wave_tag}"));
    gb.set_fp8_weights(spec.fp8_weights);
    gb.set_mme_wave(mme_wave);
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
        QsaPlan::Planned(plan_ctx),
        1,
        false,
        false,
        t,
        chunked_qsa,
        keep_cal,
    );
    gb
}

/// Recipe-name precision tag distinguishing full BF16 (`""`), hybrid BF16-dense + FP8-routed-MoE
/// (`"_hfp8"`), and full FP8 (`"_fp8"`).
pub(crate) fn q4_prec_tag(fp8_weights: bool, fp8_moe_experts: bool) -> &'static str {
    if fp8_weights {
        "_fp8"
    } else if fp8_moe_experts {
        "_hfp8"
    } else {
        ""
    }
}

/// Recipe-name readout-precision tag (`""` for BF16, `"_lm8"` for `--lm-head fp8`, `"_lm8a"` for
/// `--lm-head fp8-amax`) so readout-precision recipes never alias in the recipe cache.
pub(crate) fn q4_lm_head_tag(lm_head: crate::engine::lm_head::LmHeadPrecision) -> &'static str {
    match lm_head {
        crate::engine::lm_head::LmHeadPrecision::Bf16 => "",
        crate::engine::lm_head::LmHeadPrecision::Fp8 => "_lm8",
        crate::engine::lm_head::LmHeadPrecision::Fp8Amax => "_lm8a",
    }
}

/// Final `T = 1` readout graph: `R_last {RW, 1}` -> `F_hc_mixer` -> `lm_head` -> `logits {V, 1}` + `tokens {1, 1}`.
pub fn build_q4_head_t1_graph(spec: &ModelSpec, elf_hashes: &[(String, String)]) -> GraphBuilder {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let rw = hc_width(hc, hid);
    let lm_tag = q4_lm_head_tag(spec.lm_head);
    let mut gb = GraphBuilder::new(format!("g_q4_head_T1{lm_tag}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let r_last = gb.add_persistent_tensor("R_last", SynDataType::Bf16, &[rw, 1]);
    let (h_final, _) = append_hc_read(&mut gb, r_last, "F_hc_", "F_", hid, hc, lr, false, 1);
    let logits = crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, 1, "logits", true);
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

/// Returns the canonical graph name for a batched K=0 Qwen4 decode step.
pub fn q4_batched_step_name(b: u64, nch: u64, sampled: bool, fp8: bool) -> String {
    q4_batched_step_name_mode(b, nch, sampled, fp8, false)
}

/// [`q4_batched_step_name`] with optional Wave MME suffix (`_mmew`).
pub fn q4_batched_step_name_mode(
    b: u64,
    nch: u64,
    sampled: bool,
    fp8: bool,
    mme_wave: bool,
) -> String {
    q4_batched_step_name_prec(
        b,
        nch,
        sampled,
        fp8,
        fp8,
        crate::engine::lm_head::LmHeadPrecision::Bf16,
        mme_wave,
    )
}

/// Canonical graph name for a batched K=0 Qwen4 decode step across full precision, hybrid
/// routed-MoE precision, readout precision, and Wave MME lowering.
pub fn q4_batched_step_name_prec(
    b: u64,
    nch: u64,
    sampled: bool,
    fp8_weights: bool,
    fp8_moe_experts: bool,
    lm_head: crate::engine::lm_head::LmHeadPrecision,
    mme_wave: bool,
) -> String {
    let prec_tag = q4_prec_tag(fp8_weights, fp8_moe_experts);
    let lm_tag = q4_lm_head_tag(lm_head);
    let wave_tag = if mme_wave { "_mmew" } else { "" };
    format!(
        "g_q4_{}bstep_B{b}_C{nch}{prec_tag}{lm_tag}{wave_tag}",
        if sampled { "s" } else { "" }
    )
}

/// Shared trunk loop across `slots` (`total_rows = sum(s.t)`), returning `(layer_out, pending_xn)`.
#[allow(clippy::too_many_arguments)]
fn append_q4_decoder_trunk_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x0: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    slots: &[Q4StepSlot],
    nch: u64,
    lmax: u64,
    write_ckpt: bool,
    gdn_fast: bool,
) -> (Vec<TensorId>, Option<TensorId>) {
    append_q4_decoder_trunk_slots_mode(
        gb, spec, x0, rope_c, rope_s, slots, nch, lmax, write_ckpt, gdn_fast, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_q4_decoder_trunk_slots_mode(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x0: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    slots: &[Q4StepSlot],
    nch: u64,
    lmax: u64,
    write_ckpt: bool,
    gdn_fast: bool,
    direct_prompt: Option<DirectGrouped>,
) -> (Vec<TensorId>, Option<TensorId>) {
    let qsa_plan = if direct_prompt.is_some() { QsaPlan::Whole } else { QsaPlan::Unsplit };
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let rw = hc_width(hc, hid);
    let total_t: u64 = slots.iter().map(|s| s.t).sum();
    let ple_layers = validated_ple_layers(spec).expect("validated PLE layers");

    gb.keep_bf16_sites(&spec.bf16_sites);
    let mut r = gb.add_intermediate("R0", SynDataType::Bf16, &[rw, total_t]);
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
                &[q4.ple_embed_dim, total_t],
            );
            r = append_ple_sublayer_slots(
                gb,
                r,
                pending_xn.take(),
                ple_emb,
                slots,
                &lpfx,
                &lpfx,
                &format!("{lpfx}r_ple"),
                false,
                hid,
                hc,
                rw,
                q4.ple_embed_dim,
                write_ckpt,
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
        let (r_next, next_xn) = append_q4_decoder_slots_mode(
            gb,
            spec,
            r,
            layer_pre_xn,
            Some((&next_w, &next_xn_name)),
            spec.is_full_attention_layer(l),
            rope_c,
            rope_s,
            slots,
            &lpfx,
            &lpfx,
            &format!("{lpfx}R_out"),
            false,
            nch,
            lmax,
            qsa_plan,
            write_ckpt,
            gdn_fast,
            MOE_GROUP_ROWS,
            false,
            false,
            direct_prompt,
        );
        r = r_next;
        pending_xn = next_xn;
        layer_out.push(r);
    }
    (layer_out, pending_xn)
}

/// The residuals the Direct drafter reads after a prompt tile.
pub(crate) const Q4_DRAFT_TAPS: [&str; 5] = ["L19_R_out", "L23_R_out", "L27_R_out", "L31_R_out", "L35_R_out"];

/// Committed prompt-only Direct-SCAL Qwen4-35B-A3B step in the checkpoint's formats, BF16 or
/// FP8 (`rows` in `{128, 256, 512}`):
/// runs the FP32 GDN recurrence on a chunk state (`gaudium_gdn_grid`),
/// committed `gaudium_gdn_prep` (`flags = 0`) and `gaudium_ple_conv` (`flags = 0`)
/// writing directly to slot 0 of the opposite parity, fused `gaudium_hc_comb_norm`,
/// exact gathered Top-512 QSA, and grouped routed MoE (`C = 32`: `5` lists / `S = 320`).
/// It has no vocabulary product: the prompt's last row, the only one whose next token is asked
/// for, is always in a narrower tile.
/// Never alters replay/decode/speculative/Synapse graphs. Any other width or expert layout is
/// an error, returned before a graph is built.
pub(crate) fn build_q4_direct_prompt_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    rows: u64,
) -> Result<GraphBuilder, String> {
    if !spec.moe_routed {
        return Err(format!(
            "direct wide prompt step requires routed Qwen4 experts (got T={rows})"
        ));
    }
    let grouped = DirectGrouped::new(crate::engine::direct_experts::pass(spec, rows))?;
    spec.qwen4.as_ref().ok_or("direct wide prompt step requires a Qwen4 spec")?;
    let hid = spec.hidden;

    let mut gb = GraphBuilder::new(format!("direct_q4_prompt_T{rows}_C{nch}"));
    gb.set_fp8_weights(spec.fp8_weights);
    gb.set_chunk_slots(2);
    gb.set_mme_wave(true);

    let i32s = SynDataType::Int32;
    let ids = gb.add_persistent_tensor("ids", i32s, &[rows]);
    let cursor = gb.add_persistent_tensor("cursor", i32s, &[1]);
    let zero_slot = gb.get_or_add_persistent_tensor("zero_slot", i32s, &[1]);
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);

    let x0 = gb.add_intermediate("x0", SynDataType::Bf16, &[hid, rows]);
    gb.op_gather_bf16("embed", table, ids, x0, 1);
    let slot = [Q4StepSlot {
        pfx: String::new(),
        t: rows,
        cursor,
        slot: zero_slot,
        rp_first: None,
        ns: 1,
    }];
    append_q4_decoder_trunk_slots_mode(
        &mut gb, spec, x0, rope_c, rope_s, &slot, nch, lmax, false, true, Some(grouped),
    );
    // What a prompt tile leaves behind: the K/V, the recurrent state and the drafter's residuals.
    // The last layer's block search, attention product and experts feed none of them. (The expert
    // router's tables are scratch of the layer that writes them.)
    gb.retain_leading_to(|name, persistent| {
        (persistent && !name.contains("_mme_")) || Q4_DRAFT_TAPS.contains(&name)
    });
    Ok(gb)
}

/// [`build_q4_decode_step_graph`] with optional vector-loaded GDN row kernel (`gdn_fast`).
pub fn build_q4_decode_step_graph_with(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    gdn_fast: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_q4_decode_step_graph_mode(spec, lmax, nch, gdn_fast, false, elf_hashes)
}

/// [`build_q4_decode_step_graph_with`] with optional Wave MME routed-MoE lowering (`mme_wave`).
pub fn build_q4_decode_step_graph_mode(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    gdn_fast: bool,
    mme_wave: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    q4_decode_step_graph(spec, lmax, nch, gdn_fast, mme_wave, 0, elf_hashes)
}

/// The one-row step that Direct lowers: its recurrent layers keep a chunk state.
pub(crate) fn build_q4_direct_decode_step_graph(spec: &ModelSpec, lmax: u64, nch: u64) -> GraphBuilder {
    q4_decode_step_graph(spec, lmax, nch, true, true, 2, &[])
}

fn q4_decode_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    gdn_fast: bool,
    mme_wave: bool,
    chunk_slots: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;

    let prec_tag = q4_prec_tag(spec.fp8_weights, spec.fp8_moe_experts);
    let lm_tag = q4_lm_head_tag(spec.lm_head);
    let wave_tag = if mme_wave { "_mmew" } else { "" };
    let mut gb = GraphBuilder::new(format!("g_q4_step_T1_C{nch}{prec_tag}{lm_tag}{wave_tag}"));
    gb.set_fp8_weights(spec.fp8_weights);
    gb.set_chunk_slots(chunk_slots);
    gb.set_mme_wave(mme_wave);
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
    let one = [Q4StepSlot {
        pfx: String::new(),
        t: 1,
        cursor,
        slot,
        rp_first: None,
        ns: 1,
    }];
    let (layer_out, pending_xn) =
        append_q4_decoder_trunk_slots(&mut gb, spec, x0, rope_c, rope_s, &one, nch, lmax, false, gdn_fast);
    let r = *layer_out.last().expect("at least one trunk layer");

    gb.set_fp8_weights(false);
    gb.set_mme_wave(false);
    let (h_final, _) = match pending_xn {
        Some(xn) => append_hc_read_from_xn(&mut gb, xn, "F_hc_", "F_", hid, hc, lr, false, 1),
        None => append_hc_read(&mut gb, r, "F_hc_", "F_", hid, hc, lr, false, 1),
    };
    let logits = crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, 1, "logits", true);
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, 1]);
    gb.op_argmax_bf16("argmax", logits, tokens, 0);
    gb
}

/// Batched K=0 Qwen4 decode step across `b` lanes (`g_q4_[s]bstep_B{b}_C{nch}`): greedy
/// (`argmax`) or on-card sampled (`append_sampler_as` at `SamplerAt { base: s{j}_cursor, off: 0,
/// role: 0 }`, matching single-lane `sample_row(..., seq_pos = cursor)`).
pub fn build_q4_batched_decode_step_graph_with(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    b: u64,
    gdn_fast: bool,
    sampled: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_q4_batched_decode_step_graph_mode(spec, lmax, nch, b, gdn_fast, sampled, false, elf_hashes)
}

/// [`build_q4_batched_decode_step_graph_with`] with optional Wave MME routed-MoE lowering (`mme_wave`).
#[allow(clippy::too_many_arguments)]
pub fn build_q4_batched_decode_step_graph_mode(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    b: u64,
    gdn_fast: bool,
    sampled: bool,
    mme_wave: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    q4_batched_decode_step_graph(spec, lmax, nch, b, gdn_fast, sampled, mme_wave, 0, elf_hashes)
}

/// The greedy one-row step of `b` lanes that Direct lowers. Its recurrent layers keep a chunk state,
/// in one slot: the step never takes a row back.
pub(crate) fn build_q4_direct_batched_decode_step_graph(spec: &ModelSpec, lmax: u64, nch: u64, b: u64) -> GraphBuilder {
    q4_batched_decode_step_graph(spec, lmax, nch, b, true, false, true, 1, &[])
}

#[allow(clippy::too_many_arguments)]
fn q4_batched_decode_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    b: u64,
    gdn_fast: bool,
    sampled: bool,
    mme_wave: bool,
    chunk_slots: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    assert!(b >= 1, "batched decode step requires b >= 1");
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;

    let mut gb = GraphBuilder::new(q4_batched_step_name_prec(
        b,
        nch,
        sampled,
        spec.fp8_weights,
        spec.fp8_moe_experts,
        spec.lm_head,
        mme_wave,
    ));
    gb.set_fp8_weights(spec.fp8_weights);
    gb.set_mme_wave(mme_wave);
    gb.set_chunk_slots(chunk_slots);
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }

    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[b]);
    let zero_slot = gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]);
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);

    let slots: Vec<Q4StepSlot> = (0..b)
        .map(|j| {
            let sp = slot_pfx(j);
            let cursor = gb.add_persistent_tensor(format!("{sp}cursor"), SynDataType::Int32, &[1]);
            Q4StepSlot {
                pfx: sp,
                t: 1,
                cursor,
                slot: zero_slot,
                rp_first: None,
                ns: 1,
            }
        })
        .collect();

    let x0 = gb.add_intermediate("x0", SynDataType::Bf16, &[hid, b]);
    gb.op_gather_bf16("embed", table, ids, x0, 1);
    let (layer_out, pending_xn) = append_q4_decoder_trunk_slots(
        &mut gb, spec, x0, rope_c, rope_s, &slots, nch, lmax, false, gdn_fast,
    );
    let r = *layer_out.last().expect("at least one trunk layer");
    gb.set_fp8_weights(false);
    gb.set_mme_wave(false);

    let (h_final, _) = match pending_xn {
        Some(xn) => append_hc_read_from_xn(&mut gb, xn, "F_hc_", "F_", hid, hc, lr, false, b),
        None => append_hc_read(&mut gb, r, "F_hc_", "F_", hid, hc, lr, false, b),
    };
    // Only K=0 needs per-slot readout. The lane arena sizes this tensor for the
    // largest admitted batch, even if it is the first recipe fetched lazily.
    let logits = crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, b, "logits", true);
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, b]);
    if sampled {
        let widths = vec![1u64; b as usize];
        let cols = split_slot_cols(
            &mut gb,
            logits,
            SynDataType::Bf16,
            spec.vocab,
            &widths,
            "logits",
            |j| format!("{}logit_col", slot_pfx(j as u64)),
        );
        let toks: Vec<TensorId> = (0..b as usize)
            .map(|j| {
                let sp = slot_pfx(j as u64);
                let tok = gb.add_intermediate(format!("{sp}tokens"), SynDataType::Int32, &[1, 1]);
                let at = SamplerAt {
                    base: slots[j].cursor,
                    off: 0,
                    role: 0,
                };
                append_sampler_as(
                    &mut gb,
                    cols[j],
                    spec.vocab,
                    1,
                    &at,
                    &format!("{sp}tokens"),
                    &format!("{sp}samp_f"),
                    &format!("{sp}samp_i"),
                    Some(tok),
                );
                tok
            })
            .collect();
        gb.op_concat("tokens_cat", &toks, tokens, 1);
    } else {
        gb.op_argmax_bf16("argmax", logits, tokens, 0);
    }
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

/// Outputs of one slot inside [`Q4SpecTrunkVerifySlots`].
#[derive(Clone, Debug)]
pub(super) struct Q4SpecSlotOut {
    pub pfx: String,
    pub t: u64,
    pub cursor: TensorId,
    pub tokens: TensorId,
    pub a_out: TensorId,
    pub cursor_out: TensorId,
}

/// Outputs of the multi-slot target trunk verify + chain-accept section shared by solo and
/// batched speculative steps.
pub(super) struct Q4SpecTrunkVerifySlots {
    pub layer_out: Vec<TensorId>,
    pub depth: TensorId,
    pub slots: Vec<Q4SpecSlotOut>,
    pub total_rows: u64,
}

/// Appends the full Qwen4 target trunk verify across `widths` (`widths.len() >= 1` slots,
/// checkpointing or `gaudium_gdn_f32r` replay when `replay == true`), final mixer, LM head,
/// argmax, and per-slot `gaudium_accept_t` chain acceptance onto `gb`.
#[allow(clippy::too_many_arguments)]
pub(super) fn append_q4_spec_trunk_verify_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    widths: &[u64],
    ns: u64,
    gdn_fast: bool,
    replay: bool,
    mme_wave: bool,
) -> Q4SpecTrunkVerifySlots {
    append_q4_spec_trunk_verify_slots_inner(
        gb, spec, lmax, nch, widths, ns, gdn_fast, replay, mme_wave, false,
    )
}

/// [`append_q4_spec_trunk_verify_slots`] with per-slot cache-line-aligned readout views for
/// Direct-SCAL multi-slot verification: `logits {vocab, total_rows}` splits into per-slot
/// `s{j}_logit_col {vocab, w}` slices (each `2 * vocab * w` bytes, aligned on 128-byte lines when
/// `vocab` is a multiple of 64), and each slot runs `s{j}_argmax` into its own persistent
/// `s{j}_tokens {1, w}` buffer before `s{j}_accept`.
// TODO(rusty-bends-overhaul): prove each split logit slice `2 * vocab * w` is cache-line aligned
// and disjoint across slots, and that per-slot argmax + accept match the packed head bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub(super) fn append_q4_spec_trunk_verify_slots_split_head(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    widths: &[u64],
    ns: u64,
    gdn_fast: bool,
    replay: bool,
    mme_wave: bool,
) -> Q4SpecTrunkVerifySlots {
    assert!(
        widths.len() > 1,
        "split-head speculative trunk requires multiple slots"
    );
    assert!(
        (spec.vocab * 2).is_multiple_of(128),
        "split-head logit column bytes must be cache-line aligned (vocab={})",
        spec.vocab
    );
    append_q4_spec_trunk_verify_slots_inner(
        gb, spec, lmax, nch, widths, ns, gdn_fast, replay, mme_wave, true,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_q4_spec_trunk_verify_slots_inner(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    widths: &[u64],
    ns: u64,
    gdn_fast: bool,
    replay: bool,
    mme_wave: bool,
    split_head: bool,
) -> Q4SpecTrunkVerifySlots {
    assert!(!widths.is_empty(), "spec trunk verify requires >= 1 slot");
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let total_rows = packed_rows(widths);
    let t_max = widths.iter().copied().max().unwrap_or(1);
    let multi = widths.len() > 1;

    gb.set_fp8_weights(spec.fp8_weights);
    gb.set_mme_wave(mme_wave);
    let i32s = SynDataType::Int32;
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);

    let mut slot_ids = Vec::with_capacity(widths.len());
    let mut step_slots = Vec::with_capacity(widths.len());
    for (j, &w) in widths.iter().enumerate() {
        let sp = if multi { slot_pfx(j as u64) } else { String::new() };
        let ids = gb.add_persistent_tensor(format!("{sp}ids"), i32s, &[w]);
        let cursor = gb.add_persistent_tensor(format!("{sp}cursor"), i32s, &[1]);
        let a_in = gb.add_persistent_tensor(format!("{sp}a_in"), i32s, &[1]);
        let rp_first = replay.then(|| {
            let name = if multi {
                format!("{sp}rp_first")
            } else {
                "sp_rp_first".to_string()
            };
            gb.get_or_add_persistent_tensor(name, i32s, &[1])
        });
        slot_ids.push(ids);
        step_slots.push(Q4StepSlot {
            pfx: sp,
            t: w,
            cursor,
            slot: a_in,
            rp_first,
            ns,
        });
    }

    let all_ids = if multi {
        let cat = gb.add_intermediate("sp_all_ids", i32s, &[total_rows]);
        gb.op_concat("sp_ids_cat", &slot_ids, cat, 0);
        cat
    } else {
        slot_ids[0]
    };
    let x0 = gb.add_intermediate("x0", SynDataType::Bf16, &[hid, total_rows]);
    gb.op_gather_bf16("embed", table, all_ids, x0, 1);

    let (layer_out, pending_xn) = append_q4_decoder_trunk_slots(
        gb,
        spec,
        x0,
        rope_c,
        rope_s,
        &step_slots,
        nch,
        lmax,
        true,
        gdn_fast,
    );
    let r = *layer_out.last().expect("at least one trunk layer");
    // Final HC mixer and appended drafter / MTP sections stay BF16 (readout uses `spec.lm_head`).
    gb.set_fp8_weights(false);
    gb.set_mme_wave(false);
    let (h_final, _) = match pending_xn {
        Some(xn) => append_hc_read_from_xn(gb, xn, "F_hc_", "F_", hid, hc, lr, false, total_rows),
        None => append_hc_read(gb, r, "F_hc_", "F_", hid, hc, lr, false, total_rows),
    };
    let logits = crate::engine::lm_head::add_lm_head(gb, spec, h_final, total_rows, "logits", false);
    let slot_tokens = if split_head && multi {
        let slot_logits = split_slot_cols(
            gb,
            logits,
            SynDataType::Bf16,
            spec.vocab,
            widths,
            "logits_split",
            |j| format!("{}logit_col", slot_pfx(j as u64)),
        );
        step_slots
            .iter()
            .enumerate()
            .map(|(j, sl)| {
                let tok =
                    gb.add_persistent_tensor(format!("{}tokens", sl.pfx), i32s, &[1, sl.t]);
                gb.op_argmax_bf16(format!("{}argmax", sl.pfx), slot_logits[j], tok, 0);
                tok
            })
            .collect()
    } else {
        let tokens_all = gb.add_intermediate("tokens", i32s, &[1, total_rows]);
        gb.op_argmax_bf16("argmax", logits, tokens_all, 0);
        if multi {
            split_slot_cols(gb, tokens_all, i32s, 1, widths, "tok", |j| {
                format!("{}tok_col", slot_pfx(j as u64))
            })
        } else {
            vec![tokens_all]
        }
    };

    // Chain acceptance tables (`parent[i] = i - 1`, `depth[i] = i`) sized for widest slot
    let parent = gb.get_or_add_persistent_tensor("sp_parent", i32s, &[t_max]);
    let depth = gb.get_or_add_persistent_tensor("sp_depth", i32s, &[t_max]);
    let mut outs = Vec::with_capacity(widths.len());
    for (j, sl) in step_slots.into_iter().enumerate() {
        let sp = &sl.pfx;
        let w = sl.t;
        let a_out = gb.add_persistent_tensor(format!("{sp}a_out"), i32s, &[1]);
        let cursor_out = gb.add_persistent_tensor(format!("{sp}cursor_out"), i32s, &[1]);
        let emitted = gb.add_persistent_tensor(format!("{sp}emitted"), i32s, &[w]);
        let fix_out = gb.add_intermediate(format!("{sp}fix_out"), i32s, &[2]);
        gb.add_node(
            "gaudium_accept_t",
            format!("{sp}accept"),
            &[slot_ids[j], slot_tokens[j], sl.cursor, parent, depth],
            &[a_out, cursor_out, emitted, fix_out],
            &[],
        );
        outs.push(Q4SpecSlotOut {
            pfx: sl.pfx,
            t: w,
            cursor: sl.cursor,
            tokens: slot_tokens[j],
            a_out,
            cursor_out,
        });
    }

    Q4SpecTrunkVerifySlots {
        layer_out,
        depth,
        slots: outs,
        total_rows,
    }
}

/// Width tag used by batched speculative step recipe names (`T8` for single slot,
/// `B2_W8_2` for multi-slot).
pub(crate) fn q4_widths_tag(widths: &[u64]) -> String {
    if widths.len() == 1 {
        format!("T{}", widths[0])
    } else {
        let parts: Vec<String> = widths.iter().map(|w| w.to_string()).collect();
        format!("B{}_W{}", widths.len(), parts.join("_"))
    }
}

/// Canonical recipe name for a DFlash2 (optional MTP-gate) speculative verify step.
pub fn q4_spec_df2_step_name(
    widths: &[u64],
    nch: u64,
    mtp_gate: bool,
    nvd: u64,
    replay: bool,
    fp8: bool,
) -> String {
    q4_spec_df2_step_name_mode(widths, nch, mtp_gate, nvd, replay, fp8, false)
}

/// [`q4_spec_df2_step_name`] with optional Wave MME suffix (`_mmew`).
pub fn q4_spec_df2_step_name_mode(
    widths: &[u64],
    nch: u64,
    mtp_gate: bool,
    nvd: u64,
    replay: bool,
    fp8: bool,
    mme_wave: bool,
) -> String {
    q4_spec_df2_step_name_prec(
        widths,
        nch,
        mtp_gate,
        nvd,
        replay,
        fp8,
        fp8,
        crate::engine::lm_head::LmHeadPrecision::Bf16,
        mme_wave,
    )
}

/// Canonical recipe name for a DFlash2 (optional MTP-gate) speculative verify step across full
/// precision, hybrid routed-MoE precision, readout precision, and Wave MME lowering.
#[allow(clippy::too_many_arguments)]
pub fn q4_spec_df2_step_name_prec(
    widths: &[u64],
    nch: u64,
    mtp_gate: bool,
    nvd: u64,
    replay: bool,
    fp8_weights: bool,
    fp8_moe_experts: bool,
    lm_head: crate::engine::lm_head::LmHeadPrecision,
    mme_wave: bool,
) -> String {
    let rp = if replay { "r" } else { "" };
    let wtag = q4_widths_tag(widths);
    let prec_tag = q4_prec_tag(fp8_weights, fp8_moe_experts);
    let lm_tag = q4_lm_head_tag(lm_head);
    let wave_tag = if mme_wave { "_mmew" } else { "" };
    if mtp_gate {
        format!("g_q4_spec_df2_mtpg{rp}_{wtag}_V{nvd}_C{nch}{prec_tag}{lm_tag}{wave_tag}")
    } else {
        format!("g_q4_spec_df2{rp}_{wtag}_C{nch}{prec_tag}{lm_tag}{wave_tag}")
    }
}

/// Appends 4-stream HC mean taps (`df_tap_{i}`) and runs `dflash2::append_step_drafter_slots`
/// across `tr.slots`.
fn append_q4_df2_drafter_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    tr: &Q4SpecTrunkVerifySlots,
    lmax: u64,
) {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let taps: Vec<TensorId> = dc
        .taps
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            append_hc_mean(
                gb,
                tr.layer_out[l],
                &format!("df_tap_{i}"),
                false,
                &format!("dft{i}_"),
                hid,
                hc,
                tr.total_rows,
            )
        })
        .collect();
    let df_slots: Vec<StepSlot> = tr
        .slots
        .iter()
        .map(|sl| StepSlot {
            pfx: sl.pfx.clone(),
            samp: Default::default(),
            t: sl.t,
            cursor: sl.cursor,
            tokens: sl.tokens,
            a_out: sl.a_out,
            cursor_out: sl.cursor_out,
        })
        .collect();
    dflash2::append_step_drafter_slots(gb, spec, dc, &taps, &df_slots, tr.depth, lmax);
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
    build_q4_spec_dflash2_step_graph_slots(
        spec,
        dc,
        lmax,
        nch,
        &[t],
        ns,
        gdn_fast,
        false,
        elf_hashes,
    )
}

/// Multi-slot (and optional GDN-replay) DFlash2 speculative verify + draft step across `widths`.
#[allow(clippy::too_many_arguments)]
pub fn build_q4_spec_dflash2_step_graph_slots(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    nch: u64,
    widths: &[u64],
    ns: u64,
    gdn_fast: bool,
    replay: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_q4_spec_dflash2_step_graph_slots_mode(
        spec, dc, lmax, nch, widths, ns, gdn_fast, replay, false, elf_hashes,
    )
}

/// [`build_q4_spec_dflash2_step_graph_slots`] with optional Wave MME routed-MoE lowering (`mme_wave`).
#[allow(clippy::too_many_arguments)]
pub fn build_q4_spec_dflash2_step_graph_slots_mode(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    nch: u64,
    widths: &[u64],
    ns: u64,
    gdn_fast: bool,
    replay: bool,
    mme_wave: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let mut gb = GraphBuilder::new(q4_spec_df2_step_name_prec(
        widths,
        nch,
        false,
        dc.nvd,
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
    append_q4_df2_drafter_slots(&mut gb, spec, dc, &tr, lmax);
    gb
}

/// Recipe name of [`build_q4_df2_plain_step`].
pub(super) fn q4_df2_plain_step_name(width: u64) -> String {
    format!("g_q4_df2_plain_T{width}_C1_mmew")
}

/// Can one launch carry a greedy DFlash2 verify of `width` rows and one plain `K = 0` row?
// TODO(rusty-bends-overhaul): prove `width + 1` packed rows keep a BF16 Wave MME geometry, the
// verify rows fit the drafter block (`width <= dc.block`, the slot's replay ring rows), and the
// recipe name stays unique because every other precision is refused here.
pub(super) fn q4_df2_plain_ok(spec: &ModelSpec, dc: &DFlash2Cfg, width: u64) -> bool {
    matches!(width, 2 | 4 | 8)
        && width <= dc.block
        && !spec.fp8_weights
        && !spec.fp8_moe_experts
        && spec.lm_head == crate::engine::lm_head::LmHeadPrecision::Bf16
        && crate::engine::mme_moe::mme_wave_bf16_eligible(spec, true, false, width + 1)
}

/// One launch for two lanes on the first KV chunk (`g_q4_df2_plain_T{width}_C1_mmew`, BF16 Wave
/// MME): slot 0 is the greedy DFlash2 replay verify of `width` rows with its accept and its
/// drafter, slot 1 one ordinary `K = 0` row read out by the on-card sampler. The trunk runs once
/// over the `width + 1` packed rows, so every projection, routed-MoE wave and the readout matrix
/// are read once instead of once per launch.
///
/// Slot 0 binds what a slot of `g_q4_spec_df2r_B2_*` binds (`s0_ids {width}`, `s0_cursor`,
/// `s0_a_in`, `s0_rp_first`, replay rings of `dc.block` rows, `s0_a_out`, `s0_cursor_out`,
/// `s0_emitted`, the `s0_` drafter state). Slot 1 binds what slot 1 of `g_q4_sbstep_B2_*` binds
/// (`s1_cursor`, `zero_slot`, `s1_L*_{S,cs,ps}_{in,out}` and their one-row checkpoints, its KV
/// and indexer caches, `s1_samp_f` / `s1_samp_i`), plus its own `s1_ids {1}` and
/// `s1_tokens {1, 1}`. `L*_ple_emb` holds the `width + 1` rows, slot 0 first. The logits are not
/// kept: no host pick, penalty, log-probability or tap reads this step.
// TODO(rusty-bends-overhaul): prove slot 1's nodes equal the two-lane sampled `K = 0` step's
// slot-1 nodes, slot 0's equal a replay verify slot's, the argmax reads exactly the verify
// columns, and the accept and the drafter read no row of slot 1.
pub(super) fn build_q4_df2_plain_step(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    width: u64,
    gdn_fast: bool,
    mme_wave: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    assert!(
        q4_df2_plain_ok(spec, dc, width),
        "shared DFlash2 and K=0 step: BF16 Wave MME with 2, 4 or 8 verify rows only (width {width})"
    );
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;
    let rw = hc_width(hc, hid);
    let widths = [width, 1];
    let total_rows = packed_rows(&widths);
    let i32s = SynDataType::Int32;
    let (vp, pp) = (slot_pfx(0), slot_pfx(1));

    let mut gb = GraphBuilder::new(q4_df2_plain_step_name(width));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    gb.set_fp8_weights(spec.fp8_weights);
    // As in other batched steps, the byte model describes the unfused MoE
    // weights. Only the Wave form is eligible for compilation or execution.
    gb.set_mme_wave(mme_wave);
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);

    let ids = gb.add_persistent_tensor(format!("{vp}ids"), i32s, &[width]);
    let cursor = gb.add_persistent_tensor(format!("{vp}cursor"), i32s, &[1]);
    let a_in = gb.add_persistent_tensor(format!("{vp}a_in"), i32s, &[1]);
    let rp_first = gb.get_or_add_persistent_tensor(format!("{vp}rp_first"), i32s, &[1]);
    let plain_ids = gb.add_persistent_tensor(format!("{pp}ids"), i32s, &[1]);
    let plain_cursor = gb.add_persistent_tensor(format!("{pp}cursor"), i32s, &[1]);
    let zero_slot = gb.get_or_add_persistent_tensor("zero_slot", i32s, &[1]);
    let slots = [
        Q4StepSlot {
            pfx: vp.clone(),
            t: width,
            cursor,
            slot: a_in,
            rp_first: Some(rp_first),
            ns: dc.block,
        },
        Q4StepSlot {
            pfx: pp.clone(),
            t: 1,
            cursor: plain_cursor,
            slot: zero_slot,
            rp_first: None,
            ns: 1,
        },
    ];

    let all_ids = gb.add_intermediate("sp_all_ids", i32s, &[total_rows]);
    gb.op_concat("sp_ids_cat", &[ids, plain_ids], all_ids, 0);
    let x0 = gb.add_intermediate("x0", SynDataType::Bf16, &[hid, total_rows]);
    gb.op_gather_bf16("embed", table, all_ids, x0, 1);
    let (layer_out, pending_xn) = append_q4_decoder_trunk_slots(
        &mut gb, spec, x0, rope_c, rope_s, &slots, 1, lmax, true, gdn_fast,
    );
    let r = *layer_out.last().expect("at least one trunk layer");
    gb.set_fp8_weights(false);
    gb.set_mme_wave(false);
    let (h_final, _) = match pending_xn {
        Some(xn) => append_hc_read_from_xn(&mut gb, xn, "F_hc_", "F_", hid, hc, lr, false, total_rows),
        None => append_hc_read(&mut gb, r, "F_hc_", "F_", hid, hc, lr, false, total_rows),
    };
    let logits =
        crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, total_rows, "logits", false);
    let cols = split_slot_cols(&mut gb, logits, SynDataType::Bf16, spec.vocab, &widths, "logits", |j| {
        format!("{}logit_col", slot_pfx(j as u64))
    });

    // Slot 0 stays greedy: the argmax of its own columns feeds the accept and the drafter.
    let tokens = gb.add_intermediate(format!("{vp}tok_col"), i32s, &[1, width]);
    gb.op_argmax_bf16("argmax", cols[0], tokens, 0);
    // Slot 1 is the two-lane sampled K=0 readout of its one column, at its own cursor.
    let at = SamplerAt {
        base: plain_cursor,
        off: 0,
        role: 0,
    };
    append_sampler_as(
        &mut gb,
        cols[1],
        spec.vocab,
        1,
        &at,
        &format!("{pp}tokens"),
        &format!("{pp}samp_f"),
        &format!("{pp}samp_i"),
        None,
    );

    let parent = gb.get_or_add_persistent_tensor("sp_parent", i32s, &[width]);
    let depth = gb.get_or_add_persistent_tensor("sp_depth", i32s, &[width]);
    let a_out = gb.add_persistent_tensor(format!("{vp}a_out"), i32s, &[1]);
    let cursor_out = gb.add_persistent_tensor(format!("{vp}cursor_out"), i32s, &[1]);
    let emitted = gb.add_persistent_tensor(format!("{vp}emitted"), i32s, &[width]);
    let fix_out = gb.add_intermediate(format!("{vp}fix_out"), i32s, &[2]);
    gb.add_node(
        "gaudium_accept_t",
        format!("{vp}accept"),
        &[ids, tokens, cursor, parent, depth],
        &[a_out, cursor_out, emitted, fix_out],
        &[],
    );

    // The drafter sees the verify rows only: the plain row is cut from each tap before its mean.
    let taps: Vec<TensorId> = dc
        .taps
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            let own = split_slot_cols(
                &mut gb,
                layer_out[l],
                SynDataType::Bf16,
                rw,
                &widths,
                &format!("df_tap_rows_{i}"),
                |j| format!("{}df_tap_rows_{i}", slot_pfx(j as u64)),
            )[0];
            append_hc_mean(&mut gb, own, &format!("df_tap_{i}"), false, &format!("dft{i}_"), hid, hc, width)
        })
        .collect();
    let verify = StepSlot {
        pfx: vp,
        samp: Default::default(),
        t: width,
        cursor,
        tokens,
        a_out,
        cursor_out,
    };
    dflash2::append_step_drafter_slots(&mut gb, spec, dc, &taps, &[verify], depth, lmax);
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
    build_q4_spec_dflash2_mtp_gate_step_graph_slots(
        spec,
        dc,
        lmax,
        nch,
        &[t],
        ns,
        gdn_fast,
        false,
        elf_hashes,
    )
}

/// Multi-slot (mixed narrow/wide `widths`, optional GDN replay) DFlash2 speculative step with
/// 1-row native MTP gate (`s{j}_mtp_gate_id {1}` for lanes, `mtp_gate_id {1}` for solo).
#[allow(clippy::too_many_arguments)]
pub fn build_q4_spec_dflash2_mtp_gate_step_graph_slots(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    nch: u64,
    widths: &[u64],
    ns: u64,
    gdn_fast: bool,
    replay: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_q4_spec_dflash2_mtp_gate_step_graph_slots_mode(
        spec, dc, lmax, nch, widths, ns, gdn_fast, replay, false, elf_hashes,
    )
}

/// [`build_q4_spec_dflash2_mtp_gate_step_graph_slots`] with optional Wave MME routed-MoE lowering.
#[allow(clippy::too_many_arguments)]
pub fn build_q4_spec_dflash2_mtp_gate_step_graph_slots_mode(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    nch: u64,
    widths: &[u64],
    ns: u64,
    gdn_fast: bool,
    replay: bool,
    mme_wave: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let name = q4_spec_df2_step_name_prec(
        widths,
        nch,
        true,
        dc.nvd,
        replay,
        spec.fp8_weights,
        spec.fp8_moe_experts,
        spec.lm_head,
        mme_wave,
    );
    let mut gb = GraphBuilder::new(name);
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }

    let tr = append_q4_spec_trunk_verify_slots(
        &mut gb, spec, lmax, nch, widths, ns, gdn_fast, replay, mme_wave,
    );
    let r_last = *tr.layer_out.last().expect("at least one trunk layer");
    append_q4_df2_drafter_slots(&mut gb, spec, dc, &tr, lmax);

    let (_, d1s, _) = super::mtp::append_q4_mtp_catchup_slots(
        &mut gb,
        spec,
        r_last,
        &tr.slots,
        nch,
        lmax,
        dc.nvd,
        dflash2::DV_HEAD,
        dflash2::DV_IDS,
    );
    for (sl, d1) in tr.slots.iter().zip(d1s) {
        let pfx = &sl.pfx;
        let gate_out = gb.add_persistent_tensor(format!("{pfx}mtp_gate_id"), SynDataType::Int32, &[1]);
        gb.op_reshape(format!("{pfx}mtp_gate_out"), d1, gate_out);
    }

    gb
}

#[cfg(test)]
mod tests {
    use super::super::tests::{drafter_cfg, spec_35b};
    use super::*;
    use crate::engine::sampler::SAMP_RSEL;
    use crate::synapse::graph::TensorView;
    use std::collections::BTreeMap;

    const LMAX: u64 = 4096;

    /// A gathered-QSA core over placeholder inputs (`append_q4_qsa_core_pre_wo_cal` reads only
    /// their ids) at `t` rows, active context `lmax`, cursor offset `coff` and `plan`.
    fn qsa_core_graph(t: u64, lmax: u64, coff: u32, plan: QsaPlan) -> GraphBuilder {
        let spec = spec_35b();
        let mut gb = GraphBuilder::new("qsa_core_probe");
        let i = |gb: &mut GraphBuilder, n: &str| gb.add_persistent_tensor(n, SynDataType::Bf16, &[1]);
        let (qb, qi, qg) = (i(&mut gb, "qb"), i(&mut gb, "qi"), i(&mut gb, "qg"));
        let (k, v, ib) = (i(&mut gb, "k"), i(&mut gb, "v"), i(&mut gb, "ib"));
        let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
        let nch = lmax / KV_CHUNK;
        let _ = append_q4_qsa_core_pre_wo_cal(
            &mut gb, &spec, qb, qi, qg, k, v, ib, cursor, coff, "L_", t, nch, lmax, plan, false, None,
        );
        gb
    }

    /// A step graph has no planned workspace, so a step graph wide enough to need gathered-QSA
    /// sub-tiles is a build error, not an unprotected split; a planned graph splits. Step widths
    /// in use (at most a few dozen rows) stay unsplit at 512K context.
    #[test]
    fn an_unplanned_qsa_core_that_would_split_is_a_build_error() {
        let lmax = 524_288;
        let ctx = q4_active_ctx(lmax / KV_CHUNK, lmax);
        for t in [1u64, 8, 16, 64, 128] {
            let g = qsa_core_graph(t, lmax, 0, QsaPlan::Unsplit);
            assert_eq!(g.build_error(), None, "t={t}");
        }
        let g = qsa_core_graph(512, lmax, 0, QsaPlan::Unsplit);
        let e = g.build_error().expect("a 512-row unplanned core at 512K must be refused");
        assert!(e.contains("512-row step graph") && e.contains("128 rows"), "{e}");
        assert!(g.checked_node_io_views().is_err());
        assert!(g.direct_dependencies().is_err());
        let g = qsa_core_graph(512, lmax, 0, QsaPlan::Planned(ctx));
        assert_eq!(g.build_error(), None);
        assert!(g.node_io_views().iter().any(|n| n.name.starts_with("L_gs3_")));
    }

    /// A sub-tile cursor offset past the kernel's `i32` range is a build error the compile
    /// returns, not a panic in the middle of a request.
    #[test]
    fn a_subtile_cursor_offset_past_i32_is_a_build_error_not_a_panic() {
        let lmax = 524_288;
        let ctx = q4_active_ctx(lmax / KV_CHUNK, lmax);
        let g = qsa_core_graph(512, lmax, 0, QsaPlan::Planned(ctx));
        assert_eq!(g.build_error(), None);
        let g = qsa_core_graph(512, lmax, (i32::MAX - 10) as u32, QsaPlan::Planned(ctx));
        let e = g.build_error().expect("the shifted offset leaves i32");
        assert!(e.contains("leaves the kernel's i32 range"), "{e}");
    }

    fn replay_hashes() -> Vec<(String, String)> {
        vec![(spec_replay::GDNR_ELF.to_owned(), "r".to_owned())]
    }

    fn plain_step(width: u64, gdn_fast: bool) -> GraphBuilder {
        build_q4_df2_plain_step(&spec_35b(), &drafter_cfg(), LMAX, width, gdn_fast, true, &replay_hashes())
    }

    /// The two-lane on-card sampled `K = 0` step on the first KV chunk (BF16 Wave MME).
    fn k0_pair(gdn_fast: bool) -> GraphBuilder {
        build_q4_batched_decode_step_graph_mode(
            &spec_35b(), LMAX, 1, 2, gdn_fast, true, true, &replay_hashes(),
        )
    }

    /// The replay DFlash2 verify step over `widths` on the first KV chunk (BF16 Wave MME).
    fn verify_step(widths: &[u64], gdn_fast: bool) -> GraphBuilder {
        let dc = drafter_cfg();
        build_q4_spec_dflash2_step_graph_slots_mode(
            &spec_35b(), &dc, LMAX, 1, widths, dc.block, gdn_fast, true, true, &replay_hashes(),
        )
    }

    /// Persistent tensors as `name -> (dtype, dims)`.
    fn persistent(g: &GraphBuilder) -> BTreeMap<String, (SynDataType, Vec<u64>)> {
        g.persistent_tensor_specs().into_iter().map(|(n, dt, dims, _)| (n, (dt, dims))).collect()
    }

    type Io = Vec<(String, Vec<u64>, u64)>;
    /// A node as `(kernel, params, inputs, outputs)`, each tensor as `(name, dims, bytes)`.
    type Sig = (String, Vec<u8>, Io, Io);

    fn io(ts: &[TensorView<'_>]) -> Io {
        ts.iter().map(|t| (t.name.to_owned(), t.dims.to_vec(), t.bytes)).collect()
    }

    /// The nodes whose name passes `keep`, by name.
    fn nodes(g: &GraphBuilder, keep: impl Fn(&str) -> bool) -> BTreeMap<String, Sig> {
        let views = g.node_io_views();
        let picked: Vec<_> = views.iter().filter(|n| keep(n.name)).collect();
        let by_name: BTreeMap<String, Sig> = picked
            .iter()
            .map(|n| {
                let params = g.node_params(n.name).expect("node").to_vec();
                (n.name.to_owned(), (n.guid.to_owned(), params, io(&n.inputs), io(&n.outputs)))
            })
            .collect();
        assert_eq!(by_name.len(), picked.len(), "node names are unique");
        by_name
    }

    /// The nodes after `after` as sorted `(kernel, params, input dims, output dims)`: a section's
    /// shape, whatever its tensors are called.
    fn section_after(g: &GraphBuilder, after: &str, skip: impl Fn(&str) -> bool) -> Vec<(String, Vec<u8>, Vec<Vec<u64>>, Vec<Vec<u64>>)> {
        let views = g.node_io_views();
        let at = views.iter().position(|n| n.name == after).expect("section start");
        let dims = |ts: &[TensorView<'_>]| ts.iter().map(|t| t.dims.to_vec()).collect::<Vec<_>>();
        let mut out: Vec<_> = views[at + 1..]
            .iter()
            .filter(|n| !skip(n.name))
            .map(|n| {
                let params = g.node_params(n.name).expect("node").to_vec();
                (n.guid.to_owned(), params, dims(&n.inputs), dims(&n.outputs))
            })
            .collect();
        out.sort();
        out
    }

    fn slot_form(step_replay: bool, write_ckpt: bool, rp: bool, t: u64, ns: u64) -> (bool, bool) {
        let mut gb = GraphBuilder::new("slot_form");
        let x = gb.add_persistent_tensor("x", SynDataType::Int32, &[1]);
        let sl = Q4StepSlot {
            pfx: String::new(),
            t,
            cursor: x,
            slot: x,
            rp_first: rp.then_some(x),
            ns,
        };
        q4_slot_state_form(step_replay, write_ckpt, &sl)
    }

    #[test]
    fn slot_state_form_only_changes_a_plain_slot_of_a_replay_step() {
        // Every existing step: its slots agree, so each keeps the step's own form.
        for write_ckpt in [false, true] {
            for (t, ns) in [(1, 1), (8, 8), (2, 8)] {
                assert_eq!(slot_form(false, write_ckpt, false, t, ns), (false, write_ckpt));
                assert_eq!(slot_form(true, write_ckpt, true, t, ns), (true, write_ckpt));
            }
            // The one new case: a K=0 row next to replay slots has no ring and no checkpoints.
            assert_eq!(slot_form(true, write_ckpt, false, 1, 1), (false, false));
        }
    }

    #[test]
    #[should_panic(expected = "one K=0 row")]
    fn slot_state_form_refuses_a_wide_plain_slot() {
        slot_form(true, true, false, 2, 1);
    }

    #[test]
    #[should_panic(expected = "one K=0 row")]
    fn slot_state_form_refuses_a_plain_slot_with_a_state_ring() {
        slot_form(true, true, false, 1, 8);
    }

    #[test]
    fn df2_plain_step_is_refused_outside_bf16_wave_widths() {
        let (spec, dc) = (spec_35b(), drafter_cfg());
        for width in [2, 4, 8] {
            assert!(q4_df2_plain_ok(&spec, &dc, width));
            assert_eq!(q4_df2_plain_step_name(width), format!("g_q4_df2_plain_T{width}_C1_mmew"));
        }
        for width in [0, 1, 3, 6, 12, 16] {
            assert!(!q4_df2_plain_ok(&spec, &dc, width), "width {width}");
        }
        let mut short = dc.clone();
        short.block = 4;
        assert!(q4_df2_plain_ok(&spec, &short, 4) && !q4_df2_plain_ok(&spec, &short, 8));
        let mut fp8 = spec.clone();
        fp8.fp8_weights = true;
        fp8.fp8_moe_experts = true;
        let mut hybrid = spec.clone();
        hybrid.fp8_moe_experts = true;
        let mut lm8 = spec.clone();
        lm8.lm_head = crate::engine::lm_head::LmHeadPrecision::Fp8;
        let mut dense = spec.clone();
        dense.moe_routed = false;
        for other in [&fp8, &hybrid, &lm8, &dense] {
            assert!(!q4_df2_plain_ok(other, &dc, 8));
        }
    }

    #[test]
    #[should_panic(expected = "BF16 Wave MME")]
    fn df2_plain_step_builder_refuses_fp8() {
        let mut fp8 = spec_35b();
        fp8.fp8_weights = true;
        fp8.fp8_moe_experts = true;
        build_q4_df2_plain_step(&fp8, &drafter_cfg(), LMAX, 8, true, true, &replay_hashes());
    }

    #[test]
    fn df2_plain_step_packs_three_five_or_nine_rows_through_one_trunk() {
        let spec = spec_35b();
        let q4 = spec.qwen4.as_ref().unwrap();
        let gdn_layers = (0..spec.n_layers as usize).filter(|&l| !spec.is_full_attention_layer(l)).count();
        let ple_layers = validated_ple_layers(&spec).unwrap().len();
        // (verify rows, slot rows, slots per wave, waves, slots): nine rows need a second wave,
        // like the ten rows of `g_q4_spec_df2r_B2_W8_2`
        for (width, c, wave_slots, waves, total) in [(2, 3, 24, 1, 24), (4, 5, 40, 1, 40), (8, 9, 64, 2, 128)] {
            let rows = width + 1;
            let geom = crate::engine::mme_moe::wave_geometry(spec.experts_per_tok, rows, spec.n_experts)
                .expect("wave geometry");
            assert_eq!((geom.c, geom.wave_slots, geom.n_waves, geom.total_slots), (c, wave_slots, waves, total));
            // what the staged bucket tables take (`mme_moe::buckets`): 2..=16 rows, at most two
            // waves of 8..=64 slots in eights, and a slot for every route of every row
            assert!((2..=16).contains(&geom.c) && geom.n_waves <= 2);
            assert!((8..=64).contains(&geom.wave_slots) && geom.wave_slots % 8 == 0);
            assert!(geom.total_slots >= spec.experts_per_tok * geom.c);
            for gdn_fast in [false, true] {
                let g = plain_step(width, gdn_fast);
                assert_eq!(g.recipe_name(), format!("g_q4_df2_plain_T{width}_C1_mmew"));
                let views = g.node_io_views();
                let count = |op: &str| views.iter().filter(|n| n.guid == op).count();
                let plans: Vec<_> = views.iter().filter(|n| n.guid == "gaudium_moe_wave_plan").collect();
                assert_eq!(plans.len(), spec.n_layers as usize);
                for p in &plans {
                    assert_eq!(g.node_params(p.name).unwrap(), u32_params(&[spec.n_experts as u32, c as u32]));
                    assert_eq!(p.inputs[0].dims, [spec.experts_per_tok, rows]);
                    assert_eq!(p.outputs[2].dims, [total]);
                }
                assert_eq!(count("gaudium_moe_mgather"), spec.n_layers as usize);
                assert_eq!(count("moe_bf16"), 0);
                assert_eq!(count("gaudium_gdn_f32r"), gdn_layers);
                let plain_gdn = if gdn_fast { "gaudium_gdn_f32v" } else { "gaudium_gdn_f32" };
                assert_eq!(count(plain_gdn), gdn_layers);
                assert_eq!(count("gaudium_gdn_f32") + count("gaudium_gdn_f32v"), gdn_layers);
                assert_eq!(count("gaudium_ple_conv"), 2 * ple_layers);
                assert_eq!(count("gaudium_accept_t"), 1);
                assert_eq!(count("argmax_fwd_bf16"), 1);
                assert_eq!(count("gaudium_samp_bmax"), 1);
                assert_eq!(count("gaudium_samp_final"), 1);
                assert_eq!(count("gaudium_df_ids"), 1);
                let all: BTreeMap<_, _> =
                    g.all_tensor_specs().into_iter().map(|(n, _, dims, _)| (n, dims)).collect();
                assert_eq!(all["x0"], [spec.hidden, rows]);
                assert_eq!(all["sp_all_ids"], [rows]);
                assert_eq!(all["logits"], [spec.vocab, rows]);
                for l in validated_ple_layers(&spec).unwrap() {
                    assert_eq!(all[&format!("L{l}_ple_emb")], [q4.ple_embed_dim, rows]);
                }
            }
        }
    }

    #[test]
    fn df2_plain_step_binds_a_verify_slot_and_a_k0_slot_and_nothing_else() {
        let i32s = SynDataType::Int32;
        for gdn_fast in [false, true] {
            let k0 = persistent(&k0_pair(gdn_fast));
            for width in [2, 4, 8] {
                let got = persistent(&plain_step(width, gdn_fast));
                let verify = persistent(&verify_step(&[width, width], gdn_fast));
                let of = |m: &BTreeMap<String, (SynDataType, Vec<u64>)>, pfx: &str| -> BTreeMap<String, (SynDataType, Vec<u64>)> {
                    m.iter().filter(|(n, _)| n.starts_with(pfx)).map(|(n, s)| (n.clone(), s.clone())).collect()
                };
                // slot 0: exactly a replay verify slot of the two-lane speculative step
                assert_eq!(of(&got, "s0_"), of(&verify, "s0_"), "width {width}");
                // slot 1: exactly slot 1 of the two-lane sampled K=0 step, plus its own scalar I/O
                let mut plain = of(&k0, "s1_");
                assert!(plain.insert("s1_ids".into(), (i32s, vec![1])).is_none());
                assert!(plain.insert("s1_tokens".into(), (i32s, vec![1, 1])).is_none());
                assert_eq!(of(&got, "s1_"), plain, "width {width}");
                for (name, dims) in [("s1_samp_f", vec![8]), ("s1_samp_i", vec![8]), ("s1_cursor", vec![1])] {
                    assert_eq!(got[name].1, dims);
                }
                // the rest: the verify step's shared tensors (weights, Wave MME sentinels, router
                // and metadata, tables), with only the packed PLE rows one wider
                let shared = |m: &BTreeMap<String, (SynDataType, Vec<u64>)>| -> BTreeMap<String, (SynDataType, Vec<u64>)> {
                    m.iter()
                        .filter(|(n, _)| !n.starts_with("s0_") && !n.starts_with("s1_"))
                        .map(|(n, s)| (n.clone(), s.clone()))
                        .collect()
                };
                let (mut mine, theirs) = (shared(&got), shared(&verify));
                for (name, spec) in &theirs {
                    if name.ends_with("_ple_emb") {
                        assert_eq!(spec.1[1], 2 * width);
                        assert_eq!(mine[name], (spec.0, vec![spec.1[0], width + 1]));
                    } else {
                        assert_eq!(&mine[name], spec, "{name}");
                    }
                }
                mine.retain(|n, _| !theirs.contains_key(n));
                // and the two tensors a K=0 slot adds, as the K=0 step has them
                assert_eq!(mine.keys().map(String::as_str).collect::<Vec<_>>(), [SAMP_RSEL, "zero_slot"]);
                for (name, spec) in &mine {
                    assert_eq!(&k0[name], spec);
                }
                // no host readout of this step: the K=0 step's packed I/O and kept logits are gone
                for gone in ["ids", "tokens", "logits", "s1_emitted", "s1_a_in", "s1_a_out", "s1_rp_first", "s1_next_ids"] {
                    assert!(!got.contains_key(gone), "{gone}");
                }
            }
        }
    }

    #[test]
    fn df2_plain_slot_one_runs_the_two_lane_sampled_k0_slot_nodes() {
        for gdn_fast in [false, true] {
            let want = nodes(&k0_pair(gdn_fast), |n| n.starts_with("s1_"));
            // what has to match is in there: the state transition, the PLE conv, the sampler
            for part in ["s1_L0_gdn_prep", "s1_L0_gdn_gate", "s1_L0_gdn", "s1_tokens_sgumbel", "s1_tokens_sfinal"] {
                assert!(want.contains_key(part), "{part}");
            }
            assert!(want.keys().any(|n| n.ends_with("_ple_conv")));
            assert!(want.keys().any(|n| n.ends_with("_attn_prep")));
            for width in [2, 4, 8] {
                let g = plain_step(width, gdn_fast);
                let got = nodes(&g, |n| n.starts_with("s1_"));
                assert_eq!(got.keys().collect::<Vec<_>>(), want.keys().collect::<Vec<_>>());
                for (name, node) in &got {
                    assert_eq!(node, &want[name], "{name} at width {width}");
                }
                // recurrence: the plain kernel on the lane's single state, no checkpoint rows
                let gdn = &got["s1_L0_gdn"];
                assert_eq!(gdn.0, if gdn_fast { "gaudium_gdn_f32v" } else { "gaudium_gdn_f32" });
                assert_eq!(gdn.1, u32_params(&[0]));
                assert_eq!(gdn.2[0].0, "s1_L0_S_in");
                assert_eq!(gdn.2[6].0, "zero_slot");
                assert_eq!(gdn.3[1].0, "s1_L0_S_out");
                assert_eq!(gdn.3[2], ("s1_L0_S_ckpt".into(), vec![64, 256, spec_35b().gdn_v_heads, 1], gdn.3[2].2));
                // sampler: the lane's own parameters at its own cursor, target role, offset 0
                let gumbel = &got["s1_tokens_sgumbel"];
                assert_eq!(gumbel.1, u32_params(&[0, 0, 1]));
                let names: Vec<&str> = gumbel.2.iter().map(|t| t.0.as_str()).collect();
                assert_eq!(names[..5], ["s1_logit_col", SAMP_RSEL, "s1_cursor", "s1_samp_f", "s1_samp_i"]);
                assert_eq!(gumbel.2[0].1, [spec_35b().vocab, 1]);
                assert_eq!(got["s1_tokens_sfinal"].3[0].0, "s1_tokens");
            }
        }
    }

    #[test]
    fn df2_plain_slot_zero_stays_a_greedy_replay_verify_slot_and_alone_feeds_the_drafter() {
        let (spec, dc) = (spec_35b(), drafter_cfg());
        let rw = hc_width(spec.qwen4.as_ref().unwrap().hc_count, spec.hidden);
        for gdn_fast in [false, true] {
            for width in [2, 4, 8] {
                let g = plain_step(width, gdn_fast);
                // trunk and accept: slot 0 of the two-lane replay verify step, node for node
                let trunk = |n: &str| n.starts_with("s0_L") || n == "s0_accept";
                let got = nodes(&g, trunk);
                let want = nodes(&verify_step(&[width, width], gdn_fast), trunk);
                assert_eq!(got.keys().collect::<Vec<_>>(), want.keys().collect::<Vec<_>>());
                for (name, node) in &got {
                    assert_eq!(node, &want[name], "{name} at width {width}");
                }
                assert_eq!(got["s0_L0_gdn"].0, "gaudium_gdn_f32r");

                // readout: the argmax of the verify columns only, no sampler on them
                let views = g.node_io_views();
                let argmax = views.iter().find(|n| n.guid == "argmax_fwd_bf16").unwrap();
                assert_eq!((argmax.inputs[0].name, argmax.inputs[0].dims), ("s0_logit_col", &[spec.vocab, width][..]));
                assert_eq!((argmax.outputs[0].name, argmax.outputs[0].dims), ("s0_tok_col", &[1, width][..]));
                let solo = verify_step(&[width], gdn_fast);
                let solo_argmax = solo.node_io_views().into_iter().find(|n| n.guid == "argmax_fwd_bf16").unwrap();
                assert_eq!(g.node_params("argmax"), solo.node_params(solo_argmax.name));
                assert_eq!(solo_argmax.inputs[0].dims, argmax.inputs[0].dims);
                let split = views.iter().find(|n| n.name == "logits").unwrap();
                assert_eq!(split.inputs[0].dims, [spec.vocab, width + 1]);
                assert_eq!(split.outputs.iter().map(|t| t.name).collect::<Vec<_>>(), ["s0_logit_col", "s1_logit_col"]);
                for n in views.iter().filter(|n| n.guid.starts_with("gaudium_samp_")) {
                    assert!(n.name.starts_with("s1_tokens_"), "{}", n.name);
                    assert!(n.inputs.iter().all(|t| !t.name.starts_with("s0_")), "{}", n.name);
                }
                for n in views.iter().filter(|n| matches!(n.guid, "gaudium_accept_t" | "gaudium_df_ids" | "gaudium_df_next")) {
                    assert_eq!(n.inputs.iter().filter(|t| t.name == "s0_tok_col").count(), 1, "{}", n.name);
                }

                // drafter: the plain row is cut from every tap, and what follows the accept is
                // the single-stream drafter section over `width` rows
                let cut = |n: &str| n.starts_with("df_tap_rows_");
                let cuts: Vec<_> = views.iter().filter(|n| cut(n.name)).collect();
                assert_eq!(cuts.len(), dc.taps.len());
                for n in &cuts {
                    assert_eq!(n.inputs[0].dims, [rw, width + 1]);
                    assert_eq!(n.outputs.iter().map(|t| t.dims.to_vec()).collect::<Vec<_>>(), [vec![rw, width], vec![rw, 1]]);
                }
                assert_eq!(
                    section_after(&g, "s0_accept", cut),
                    section_after(&solo, "accept", |_| false),
                    "width {width}"
                );
                let at = views.iter().position(|n| n.name == "s0_accept").unwrap();
                for n in &views[at + 1..] {
                    assert!(n.inputs.iter().all(|t| !t.name.starts_with("s1_")), "{} reads slot 1", n.name);
                }
                let all: BTreeMap<_, _> = g.all_tensor_specs().into_iter().map(|(n, _, dims, _)| (n, dims)).collect();
                for i in 0..dc.taps.len() {
                    assert_eq!(all[&format!("df_tap_{i}")], [spec.hidden, width]);
                }
            }
        }
    }

    #[test]
    fn split_head_two_slot_verify_keeps_exact_trunk_and_aligns_per_slot_head_views() {
        let spec = spec_35b();
        for w in [1u64, 4u64] {
            let mut packed = GraphBuilder::new(format!("packed_{w}"));
            let _ = append_q4_spec_trunk_verify_slots(
                &mut packed,
                &spec,
                LMAX,
                1,
                &[w, w],
                4,
                true,
                true,
                true,
            );
            let mut split = GraphBuilder::new(format!("split_{w}"));
            let tr = append_q4_spec_trunk_verify_slots_split_head(
                &mut split,
                &spec,
                LMAX,
                1,
                &[w, w],
                4,
                true,
                true,
                true,
            );
            assert_eq!(tr.total_rows, 2 * w);
            assert_eq!(tr.slots.len(), 2);

            // Trunk through logits_gemm is node-for-node identical.
            let is_trunk = |n: &str| {
                !matches!(
                    n,
                    "argmax" | "tok" | "logits_split" | "s0_argmax" | "s1_argmax" | "s0_accept" | "s1_accept"
                )
            };
            assert_eq!(nodes(&split, is_trunk), nodes(&packed, is_trunk));

            // Split head emits per-slot cache-aligned logit slices and persistent per-slot tokens.
            let pers = persistent(&split);
            for j in 0..2 {
                assert_eq!(pers[&format!("s{j}_tokens")], (SynDataType::Int32, vec![1, w]));
                assert_eq!(pers[&format!("s{j}_ids")], (SynDataType::Int32, vec![w]));
                assert_eq!(pers[&format!("s{j}_emitted")], (SynDataType::Int32, vec![w]));
                assert_eq!(pers[&format!("s{j}_rp_first")], (SynDataType::Int32, vec![1]));
            }
            let views = split.node_io_views();
            let ls = views.iter().find(|n| n.name == "logits_split").unwrap();
            assert_eq!(ls.guid, "split");
            assert_eq!(ls.inputs[0].dims, [spec.vocab, 2 * w]);
            assert_eq!(ls.outputs[0].name, "s0_logit_col");
            assert_eq!(ls.outputs[1].name, "s1_logit_col");
            assert_eq!(ls.outputs[0].bytes % 128, 0);
            assert_eq!(ls.outputs[1].bytes % 128, 0);
            for j in 0..2 {
                let am = views.iter().find(|n| n.name == format!("s{j}_argmax")).unwrap();
                assert_eq!(am.inputs[0].name, format!("s{j}_logit_col"));
                assert_eq!(am.outputs[0].name, format!("s{j}_tokens"));
                let ac = views.iter().find(|n| n.name == format!("s{j}_accept")).unwrap();
                assert_eq!(ac.inputs[1].name, format!("s{j}_tokens"));
            }
        }
    }
}
