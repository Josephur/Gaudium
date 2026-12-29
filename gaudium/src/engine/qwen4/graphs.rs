//! Graph builders of the Qwen4-MoE steps that Direct lowers on Intel Gaudi 2.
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

use crate::core::qwen4::{
    qsa_gather_row_bytes_checked, qsa_gather_slots_checked, qsa_gather_subtile, qsa_qb_rows, qsa_span_cols,
    validate_q4_hc, validate_q4_ple_layer_id,
};
use crate::engine::direct_gdn;
use crate::engine::mme_moe::DirectGrouped;
use crate::engine::moe::{append_moe_sublayer_with, MOE_GROUP_ROWS};
use crate::engine::shared::drafts::dspine::{cat_slot_cols, packed_rows, split_slot_cols};
use crate::engine::shared::wave_graph::add_linear_bf16_interm;
use crate::engine::shared::kv::KV_CHUNK;
use crate::engine::shared::wave_names::slot_pfx;
use crate::model_spec::ModelSpec;
use crate::graph::{ops::u32_params, DataType as SynDataType, GraphBuilder as NeutralGraph, TensorId};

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
/// Bytes the twelve kernel intermediates of one gathered-QSA core may take in a step graph
/// (`verified::q4_qsa_gather_subtile`). At 253,952 positions Qwen4-35B-A3B needs about 5.75 MiB a
/// row, so 256 rows fit.
pub const Q4_QSA_GATHER_WS_BUDGET: u64 = 1536 * 1024 * 1024;

/// History rows of the PLE conv state for the kernel's geometry (`verified::q4_ple_conv_state_len`).
pub fn ple_state_rows() -> u64 {
    crate::verified::q4_ple_conv_state_len(PLE_CONV_TAPS, PLE_CONV_DILATION)
        .expect("the PLE kernel's state length fits in u64")
}

/// Static VLM block staging limit in `hc_comb_norm_gaudi2.c` (`sv0[24], sv1[24]` = 12 KB <= 16 KB SF-limited VLM).
pub const HC_COMB_NORM_VLM_BLOCKS: u64 = 24;
/// Maximum HC streams broadcast by `hc_comb_norm_gaudi2.c` (`inj` vector lanes 0..3).
pub const HC_COMB_NORM_MAX_STREAMS: u64 = 4;

/// Whether `gaudium_hc_comb_norm` supports `(hid, hc)` via `verified::q4_hc_comb_norm_fits`.
pub fn hc_comb_norm_ok(hid: u64, hc: u64) -> bool {
    crate::verified::q4_hc_comb_norm_fits(hid, hc, HC_COMB_NORM_VLM_BLOCKS, HC_COMB_NORM_MAX_STREAMS)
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

/// Whether a gathered-QSA core is held to the working-memory budget of its rows
/// (`verified::q4_qsa_gather_subtile`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QsaPlan {
    /// A step graph (decode, lanes, MTP, DFlash2) whose rows fit [`Q4_QSA_GATHER_WS_BUDGET`] at its
    /// own context. A wider step graph records a build error ([`NeutralGraph::fail`]).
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
    gb: &mut NeutralGraph,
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
        hid,
        hc,
        lr,
        use_combine,
        t,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_hc_read_from_xn_as(
    gb: &mut NeutralGraph,
    xn: TensorId,
    wpfx: &str,
    apfx: &str,
    out_name: &str,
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

    let mixed = gb.add_intermediate(out_name, SynDataType::Bf16, &[hid, t]);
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
    gb: &mut NeutralGraph,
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
        hid,
        hc,
        lr,
        use_combine,
        t,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_hc_read_as(
    gb: &mut NeutralGraph,
    r_in: TensorId,
    wpfx: &str,
    apfx: &str,
    out_name: &str,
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
    gb: &mut NeutralGraph,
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
    gb: &mut NeutralGraph,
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
    gb: &mut NeutralGraph,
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
    gb: &mut NeutralGraph,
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

/// Multi-slot PLE sublayer: projects packed `ple_emb {ple_dim, total_rows}` and runs
/// `gaudium_ple_gate` + norms once over all `total_rows`, then runs `gaudium_ple_conv` per slot
/// (splitting/concatenating only when `slots.len() > 1` so each slot reads/writes its own
/// `s{j}_L{l}_ps_in/ps_ck/ps_out` state).
#[allow(clippy::too_many_arguments)]
pub fn append_ple_sublayer_slots(
    gb: &mut NeutralGraph,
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

#[allow(clippy::too_many_arguments)]
fn append_q4_gdn_slots_cal_mode(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    x: TensorId,
    slots: &[Q4StepSlot],
    wpfx: &str,
    spfx: &str,
    write_ckpt: bool,
    gdn_fast: bool,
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
        true,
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

    // Every slot's rows of the two projections.
    let rows_of = |gb: &mut NeutralGraph| -> (Vec<TensorId>, Vec<TensorId>) {
        let widths: Vec<u64> = slots.iter().map(|s| s.t).collect();
        if slots.len() == 1 {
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
        }
    };
    // (one row a slot on a chunk state: each slot's layer is one launch, up to its rows of the output)
    let one_row = chunk_state && !direct_prompt
        && slots.iter().all(|sl| sl.t == 1 && matches!(q4_slot_state_form(replay, write_ckpt, sl), (true, _) | (_, false)));

    let core_in = if one_row {
        let (qkvzs, bas) = rows_of(gb);
        let (name, form) = if use_gdn_post_fp8 { ("core_xq", SynDataType::Fp8_143) } else { ("core", SynDataType::Bf16) };
        let scale = use_gdn_post_fp8.then(|| gb.get_or_add_persistent_tensor(format!("{wpfx}core_cs"), SynDataType::Float, &[1]));
        let mut cores = Vec::with_capacity(slots.len());
        for (j, sl) in slots.iter().enumerate() {
            let (replay, _) = q4_slot_state_form(replay, write_ckpt, sl);
            let ssp = format!("{}{spfx}", sl.pfx);
            let core = gb.add_intermediate(format!("{ssp}{name}"), form, &[hv * dl, 1]);
            direct_gdn::graph::one(gb, spec, [qkvzs[j], bas[j], sl.slot, sl.cursor], replay.then_some(sl.ns), chunk_slots, wpfx, &ssp, scale, core);
            cores.push(core);
        }
        if let [core] = cores[..] { core } else { cat_slot_cols(gb, &cores, form, &[hv * dl, t], 1, &format!("{spfx}{name}")) }
    } else {
        let (qkvzs, bas) = rows_of(gb);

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
                preps.push(direct_gdn::graph::wide_prep(gb, spec, &ssp, st, [qkvzs[j], conv_w, cs_in, conv_b, sl.slot], cs_out, ba_in));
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
                direct_gdn::graph::wide(gb, spec, &ssp, st, &preps[j], o, false, None);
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
                direct_gdn::graph::step(gb, spec, &ssp, chunk_slots, [q, k, v, eg, beta], [sl.cursor, word], o);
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
            let core = gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t]);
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
    gb: &mut NeutralGraph,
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
        true,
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
            // (`engine/qwen4/direct/values.rs`; no other engine has such a spec)
            if spec.fp8_values { SynDataType::Fp8_143 } else { SynDataType::Bf16 },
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

        // 4..12. The gathered QSA core.
        cores.push(append_q4_qsa_core_pre_wo_cal(
            gb, spec, qb, qi, qgs[j], kcache, vcache, ibcache, sl.cursor, 0, &ssp, st, nch, lmax,
            plan, core_cs,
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

/// Gathered QSA sparse attention core starting from prepped queries (`qb`, `qi`), output gate
/// (`qg`), and caches (`kcache`, `vcache`, `ibcache`) at `cursor + coff` (`coff` is signed `i32`
/// bit-cast to `u32`, e.g. `0` for in-place passes or `u32::MAX` (`-1`) for the accepted row of
/// an MTP catch-up anchored at `cursor_out`). Emits `core {nh*dh, t}` before `W_o`.
#[allow(clippy::too_many_arguments)]
pub(super) fn append_q4_qsa_core_pre_wo(
    gb: &mut NeutralGraph,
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
        QsaPlan::Unsplit, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_q4_qsa_core_pre_wo_cal(
    gb: &mut NeutralGraph,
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
    fp8_cs: Option<TensorId>,
) -> TensorId {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let nblk = crate::core::qwen4::qsa_partition(q4.indexer_budget, q4.indexer_compress_ratio).0;
    let g_slots = qsa_gather_slots_checked(nblk).expect("QSA gather slots overflow");
    let act_ctx = q4_active_ctx(nch, lmax);
    let nb = crate::core::qwen4::qsa_partition(act_ctx, q4.indexer_compress_ratio).0;
    let nw = act_ctx.div_ceil(2048);
    let nbw = nb.div_ceil(2048);
    if plan == QsaPlan::Unsplit {
        let fit = qsa_gather_subtile(t, qsa_gather_row_bytes_at(spec, act_ctx), Q4_QSA_GATHER_WS_BUDGET);
        if fit < t {
            gb.fail(format!(
                "qwen4: a {t}-row step graph at context {act_ctx} gathers more than the {fit} rows its working-memory budget holds"
            ));
        }
    }
    append_q4_qsa_core_block(
        gb, spec, qb, qi, qg, kcache, vcache, ibcache, cursor, coff, spfx, t, nblk, g_slots, nb, nw, nbw, fp8_cs,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_q4_qsa_core_block(
    gb: &mut NeutralGraph,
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
    fp8_cs: Option<TensorId>,
) -> TensorId {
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

    // 12. Output gate (`* sigmoid(gate)`) -> core[_xq] {NH*DH, T}
    if let Some(cs) = fp8_cs {
        let core_xq =
            gb.add_intermediate(format!("{spfx}core_xq"), SynDataType::Fp8_143, &[nh * dh, t]);
        gb.add_node(
            "gaudium_attn_post_f32_fp8",
            format!("{spfx}attn_post"),
            &[ao, qg, cs],
            &[core_xq],
            &[],
        );
        return core_xq;
    }
    let core = gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, t]);
    gb.add_node(
        "gaudium_attn_post_f32",
        format!("{spfx}attn_post"),
        &[ao, qg],
        &[core],
        &[],
    );
    core
}

/// [`append_q4_qsa_core_pre_wo`] followed by `W_o` -> `attn {H, t}`.
#[allow(clippy::too_many_arguments)]
pub(super) fn append_q4_qsa_core_at(
    gb: &mut NeutralGraph,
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

#[allow(clippy::too_many_arguments)]
fn append_q4_decoder_slots_mode(
    gb: &mut NeutralGraph,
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
        true,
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
        false,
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
            false,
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

// ============================================================================
// Monolithic decode recipes (K = 0 single-token and DFlash2 verify + draft)
// ============================================================================

/// Shared trunk loop across `slots` (`total_rows = sum(s.t)`), returning `(layer_out, pending_xn)`.
#[allow(clippy::too_many_arguments)]
fn append_q4_decoder_trunk_slots(
    gb: &mut NeutralGraph,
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
    gb: &mut NeutralGraph,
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
/// It has no vocabulary product. A final block needs a separate one-row readout.
/// Never alters replay/decode/speculative/Synapse graphs. Any other width or expert layout is
/// an error, returned before a graph is built.
pub(crate) fn build_q4_direct_prompt_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    rows: u64,
) -> Result<NeutralGraph, String> {
    if !spec.moe_routed {
        return Err(format!(
            "direct wide prompt step requires routed Qwen4 experts (got T={rows})"
        ));
    }
    let grouped = DirectGrouped::new(crate::engine::direct_experts::pass(spec, rows))?;
    spec.qwen4.as_ref().ok_or("direct wide prompt step requires a Qwen4 spec")?;
    let hid = spec.hidden;

    let mut gb = NeutralGraph::new(format!("direct_q4_prompt_T{rows}_C{nch}"));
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

/// The one-row step that Direct lowers: its recurrent layers keep a chunk state.
pub(crate) fn build_q4_direct_decode_step_graph(spec: &ModelSpec, lmax: u64, nch: u64) -> NeutralGraph {
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;

    let prec_tag = q4_prec_tag(spec.fp8_weights, spec.fp8_moe_experts);
    let lm_tag = q4_lm_head_tag(spec.lm_head);
    let mut gb = NeutralGraph::new(format!("g_q4_step_T1_C{nch}{prec_tag}{lm_tag}_mmew"));
    gb.set_fp8_weights(spec.fp8_weights);
    gb.set_chunk_slots(2);
    gb.set_mme_wave(true);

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
        append_q4_decoder_trunk_slots(&mut gb, spec, x0, rope_c, rope_s, &one, nch, lmax, false, true);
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

/// The greedy one-row step of `b` lanes that Direct lowers (`g_q4_bstep_B{b}_C{nch}`). Its recurrent
/// layers keep a chunk state, in one slot: the step never takes a row back.
pub(crate) fn build_q4_direct_batched_decode_step_graph(spec: &ModelSpec, lmax: u64, nch: u64, b: u64) -> NeutralGraph {
    assert!(b >= 1, "batched decode step requires b >= 1");
    let q4 = spec.qwen4.as_ref().expect("Qwen4Spec required");
    let hid = spec.hidden;
    let hc = q4.hc_count;
    let lr = q4.hc_lowrank;

    let prec_tag = q4_prec_tag(spec.fp8_weights, spec.fp8_moe_experts);
    let lm_tag = q4_lm_head_tag(spec.lm_head);
    let mut gb = NeutralGraph::new(format!("g_q4_bstep_B{b}_C{nch}{prec_tag}{lm_tag}_mmew"));
    gb.set_fp8_weights(spec.fp8_weights);
    gb.set_mme_wave(true);
    gb.set_chunk_slots(1);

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
        &mut gb, spec, x0, rope_c, rope_s, &slots, nch, lmax, false, true,
    );
    let r = *layer_out.last().expect("at least one trunk layer");
    gb.set_fp8_weights(false);
    gb.set_mme_wave(false);

    let (h_final, _) = match pending_xn {
        Some(xn) => append_hc_read_from_xn(&mut gb, xn, "F_hc_", "F_", hid, hc, lr, false, b),
        None => append_hc_read(&mut gb, r, "F_hc_", "F_", hid, hc, lr, false, b),
    };
    let logits = crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, b, "logits", true);
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, b]);
    gb.op_argmax_bf16("argmax", logits, tokens, 0);
    gb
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
    pub slots: Vec<Q4SpecSlotOut>,
}

/// Appends the full Qwen4 target trunk verify across `widths` (`widths.len() >= 1` slots,
/// checkpointing or `gaudium_gdn_f32r` replay when `replay == true`), final mixer, LM head,
/// argmax, and per-slot `gaudium_accept_t` chain acceptance onto `gb`.
#[allow(clippy::too_many_arguments)]
pub(super) fn append_q4_spec_trunk_verify_slots(
    gb: &mut NeutralGraph,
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
    gb: &mut NeutralGraph,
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
    gb: &mut NeutralGraph,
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
        slots: outs,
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

#[cfg(test)]
mod tests {
    use super::super::tests::spec_35b;
    use super::*;
    use crate::synapse::graph::{GraphBuilder, TensorView};
    use std::collections::BTreeMap;

    const LMAX: u64 = 4096;

    /// A gathered-QSA core over placeholder inputs (`append_q4_qsa_core_pre_wo_cal` reads only
    /// their ids) at `t` rows, active context `lmax` and `plan`.
    fn qsa_core_graph(t: u64, lmax: u64, plan: QsaPlan) -> GraphBuilder {
        let spec = spec_35b();
        let mut gb = GraphBuilder::new("qsa_core_probe");
        let i = |gb: &mut NeutralGraph, n: &str| gb.add_persistent_tensor(n, SynDataType::Bf16, &[1]);
        let (qb, qi, qg) = (i(&mut gb, "qb"), i(&mut gb, "qi"), i(&mut gb, "qg"));
        let (k, v, ib) = (i(&mut gb, "k"), i(&mut gb, "v"), i(&mut gb, "ib"));
        let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
        let nch = lmax / KV_CHUNK;
        let _ = append_q4_qsa_core_pre_wo_cal(
            &mut gb, &spec, qb, qi, qg, k, v, ib, cursor, 0, "L_", t, nch, lmax, plan, None,
        );
        gb
    }

    /// A step graph whose rows gather more than the budget holds is a build error; a prompt step, whose
    /// scratch Direct plans, is not held to it. Step widths in use (at most a few dozen rows) fit at
    /// 512K context.
    #[test]
    fn a_step_that_gathers_past_the_budget_is_a_build_error() {
        let lmax = 524_288;
        for t in [1u64, 8, 16, 64, 128] {
            let g = qsa_core_graph(t, lmax, QsaPlan::Unsplit);
            assert_eq!(g.build_error(), None, "t={t}");
        }
        let g = qsa_core_graph(512, lmax, QsaPlan::Unsplit);
        let e = g.build_error().expect("a 512-row step at 512K must be refused");
        assert!(e.contains("512-row step graph") && e.contains("128 rows"), "{e}");
        assert!(g.checked_node_io_views().is_err());
        assert!(g.direct_dependencies().is_err());
        let g = qsa_core_graph(512, lmax, QsaPlan::Whole);
        assert_eq!(g.build_error(), None);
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
