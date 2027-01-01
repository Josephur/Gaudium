//! Packed multi-lane mixer lowering: shared stateless projections run ONCE across all
//! `total_rows`, while stateful GDP recurrence and Sparse MQA indexer+attention dispatch
//! independently per slice `m in 0..M` against each lane's own state spans and `ctx_bucket_m`.

use super::super::helpers::{estimate_ffn_cost, estimate_scan_cost, fp8_mixer_cost, push_gdp_step};
use super::super::residual::MixerUpdate;
use super::layout::{PackedCtrlLayout, PackedProgramKey};
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{
    decode_indexer_scan, emit_sparse_qkv, push_dsa_step, push_unique_span, MixerFormats, MixerInput,
    PinnedLauncher,
};
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::residual_write::emit_update_product;
use crate::engine::nemochonk::cards::stage_loader::{MixerWeightsPlan, StageBlockPlan};
use crate::engine::nemochonk::experts::dense::DenseFfnConfig;
use crate::engine::nemochonk::experts::moe::{emit_bf16_nk_rows, MoeBlockConfig};
use crate::engine::nemochonk::experts::weights::{
    DensePrecision, MoeWeightSpans, V2Fp8WeightSpans,
};
use crate::engine::nemochonk::recurrent::{
    lower_gate_strided, lower_grid, lower_post, lower_preps, GdpGeometry, GDP_DK, GDP_DV,
    GDP_HOUSEHOLDER,
};
use crate::engine::nemochonk::sparse::{
    lower_idx_prep, lower_layernorm, lower_sparse_attention, DsaGeometry, DSA_HEAD_DIM,
    DSA_IDX_HEAD_DIM,
};
use crate::engine::nemochonk::spec::{DsaSharing, NemoChonkSpec};
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::{arena::Span, packets::dag::Node};
use std::collections::{BTreeMap, BTreeSet};

/// Emits one trunk block's mixer for `M` packed lanes:
/// - **GDP:** shared `WresReadNorm`, `wqkv`, `wo_gate`, `w_decay_pad`, `w_beta_pad` ONCE across
///   `total_rows`; parallel per-slice `gdp_gate -> gdp_preps -> gdp_grid` against each lane `m`'s
///   own state/conv spans; shared `gdp_post` + `wo` ONCE across `total_rows`.
/// - **Sparse MQA:** shared `WresReadNorm`, indexer `layernorm`/`wq_b`/`wk`/`weights_proj`, and
///   attention `wq`/`wk`/`wv` ONCE across `total_rows`; parallel per-slice `dsa_idx_prep` +
///   `indexer_scan(ctx_bucket_m)` + `sparse_attention` against each lane `m`'s own KV/indexer
///   caches and disjoint `s_out_pos_m` subspan; shared `wo` ONCE across `total_rows`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_packed_block_mixer(
    launcher: &dyn PinnedLauncher,
    blk_plan: &StageBlockPlan,
    arena_base: Span,
    bound_lanes: &[BoundLaneState],
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    gdp_index_of_block: &BTreeMap<usize, usize>,
    sparse_index_of_block: &BTreeMap<usize, usize>,
    key: &PackedProgramKey,
    ctrl: &PackedCtrlLayout,
    d: u32,
    s: u32,
    total_rows: u32,
    norm_eps: f32,
    block_in: Span,
    block_in_tails: &[usize],
    s_out_pos: Span,
    pre_h_mixer: &mut Option<MixerInput>,
    g_sc: &mut ScratchBump,
    g_nodes: &mut Vec<Node>,
    g_reuse: &mut Vec<Span>,
    g_seen: &mut BTreeSet<(u64, u64)>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<MixerUpdate, String> {
    let slices = key.slices();
    Ok(match &blk_plan.mixer {
        MixerWeightsPlan::Gdp(gp) => {
            let gw = gp.bind(
                arena_base
                    .subspan(blk_plan.mixer_slice.offset, gp.total_bytes)
                    .map_err(|e| e.to_string())?,
            )?;
            let gdp_idx = *gdp_index_of_block.get(&blk_plan.block_idx).ok_or_else(|| {
                format!("missing GDP state index for block {}", blk_plan.block_idx)
            })?;

            let h = gdp_geom.heads;
            let conv_dim = gdp_geom.conv_channels;
            let out_dim = h * GDP_DV;

            // 1. Shared stateless WresReadNorm + 4 MME input projections ONCE across `total_rows`.
            let input = match pre_h_mixer.take() {
                Some(ready) => ready,
                None => MixerInput::read(
                    launcher, on_pinned, MixerFormats::of(gp.proj_precision == DensePrecision::Fp8, true),
                    [d, s, total_rows], norm_eps, [block_in, gw.mixer_read_logit, gw.mixer_norm_w],
                    block_in_tails, g_sc, g_nodes,
                )?,
            };
            let (s_h, rn_deps) = (input.rows()?, input.deps.clone());

            let s_qkv = g_sc.take(conv_dim, total_rows, 2)?;
            let s_z = g_sc.take(out_dim, total_rows, 2)?;
            let s_dec = g_sc.take(gp.decay_pad_rows, total_rows, 2)?;
            let s_beta_in = g_sc.take(gp.beta_pad_rows, total_rows, 2)?;
            let s_eg = g_sc.take(64, total_rows, 4)?;
            let s_beta = g_sc.take(64, GDP_HOUSEHOLDER * total_rows, 4)?;
            let s_o = g_sc.take(GDP_DV, h * total_rows, 4)?;
            let s_core = g_sc.take(out_dim, total_rows, 2)?;
            let s_u = g_sc.take(d, total_rows, 2)?;

            // In FP8 the two wide products share one conversion of `s_h`.
            let (n_wqkv, n_wogate) = match gp.proj_precision {
                DensePrecision::Bf16 => (
                    emit_bf16_nk_rows(
                        total_rows, d, conv_dim, [s_h, gw.wqkv, s_qkv], &rn_deps, g_nodes,
                    )?,
                    emit_bf16_nk_rows(
                        total_rows, d, out_dim, [s_h, gw.wo_gate, s_z], &rn_deps, g_nodes,
                    )?,
                ),
                DensePrecision::Fp8 => {
                    let wqkv_sc = gw.wqkv_scale.ok_or("FP8 GDP missing wqkv_scale")?;
                    let wog_sc = gw.wo_gate_scale.ok_or("FP8 GDP missing wo_gate_scale")?;
                    let done = input.emit_fp8_products(
                        launcher,
                        on_pinned,
                        total_rows,
                        d,
                        &[&[(conv_dim, gw.wqkv, wqkv_sc, s_qkv), (out_dim, gw.wo_gate, wog_sc, s_z)]],
                        &rn_deps,
                        g_sc,
                        g_nodes,
                    )?;
                    (done.clone(), done)
                }
            };
            let n_wdec = emit_bf16_nk_rows(
                total_rows,
                d,
                gp.decay_pad_rows,
                [s_h, gw.w_decay_pad, s_dec],
                &rn_deps,
                g_nodes,
            )?;
            let n_wbeta = emit_bf16_nk_rows(
                total_rows,
                d,
                gp.beta_pad_rows,
                [s_h, gw.w_beta_pad, s_beta_in],
                &rn_deps,
                g_nodes,
            )?;
            let mut gate_deps = Vec::with_capacity(n_wdec.len() + n_wbeta.len());
            gate_deps.extend_from_slice(&n_wdec);
            gate_deps.extend_from_slice(&n_wbeta);

            // 2. Per-slice stateful GDP (`gdp_gate -> gdp_preps -> gdp_grid`) on disjoint subspans
            //    and each lane's own `BoundGdpBlock`.
            let qkv_row_b = u64::from(conv_dim) * 2;
            let dec_row_b = u64::from(gp.decay_pad_rows) * 2;
            let beta_in_row_b = u64::from(gp.beta_pad_rows) * 2;
            let eg_row_b = 64u64 * 4;
            let beta_row_b = 64u64 * u64::from(GDP_HOUSEHOLDER) * 4;
            let o_row_b = u64::from(GDP_DV) * u64::from(h) * 4;

            let mut all_grid_tails = Vec::with_capacity(slices.len() + n_wogate.len());
            all_grid_tails.extend_from_slice(&n_wogate);

            for (m, sl) in slices.iter().enumerate() {
                let bg = bound_lanes[m].gdp[gdp_idx];
                let bg_conv_side = bg.conv_side();
                let kp = bg.kp.ok_or_else(|| {
                    format!(
                        "GDP block {} lane {} missing grid kp buffer",
                        blk_plan.block_idx, sl.lane
                    )
                })?;
                let p = bg.p.ok_or_else(|| {
                    format!(
                        "GDP block {} lane {} missing grid p buffer",
                        blk_plan.block_idx, sl.lane
                    )
                })?;
                for sp in [bg.conv, bg.state, kp, p] {
                    push_unique_span(g_reuse, g_seen, sp);
                }

                let ro = u64::from(sl.row_offset);
                let rc = u64::from(sl.row_count);
                let s_dec_m = s_dec
                    .subspan(ro * dec_row_b, rc * dec_row_b)
                    .map_err(|e| format!("packed gdp s_dec[{m}]: {e}"))?;
                let s_beta_in_m = s_beta_in
                    .subspan(ro * beta_in_row_b, rc * beta_in_row_b)
                    .map_err(|e| format!("packed gdp s_beta_in[{m}]: {e}"))?;
                let s_eg_m = s_eg
                    .subspan(ro * eg_row_b, rc * eg_row_b)
                    .map_err(|e| format!("packed gdp s_eg[{m}]: {e}"))?;
                let s_beta_m = s_beta
                    .subspan(ro * beta_row_b, rc * beta_row_b)
                    .map_err(|e| format!("packed gdp s_beta[{m}]: {e}"))?;

                let gate_step = lower_gate_strided(
                    gdp_geom,
                    sl.row_count,
                    gp.decay_pad_rows,
                    gp.beta_pad_rows,
                    s_dec_m,
                    s_beta_in_m,
                    gw.a_log,
                    gw.dt_bias,
                    ctrl.s_gdp_slots[m][gdp_idx][0],
                    s_eg_m,
                    s_beta_m,
                )
                .map_err(|e| e.to_string())?;
                let n_gate =
                    push_gdp_step(launcher, &gate_step, gate_deps.clone(), g_nodes, on_pinned)?;

                let mut prev_chunk: Vec<usize> = Vec::new();
                for (ci, &(rel_off, chunk_rows)) in ctrl.slice_gdp_chunks[m].iter().enumerate() {
                    let r_abs = u64::from(sl.row_offset + rel_off);
                    let cr = u64::from(chunk_rows);
                    let s_qkv_c = s_qkv
                        .subspan(r_abs * qkv_row_b, cr * qkv_row_b)
                        .map_err(|e| format!("packed gdp s_qkv[{m}][{ci}]: {e}"))?;
                    let s_eg_c = s_eg
                        .subspan(r_abs * eg_row_b, cr * eg_row_b)
                        .map_err(|e| format!("packed gdp s_eg_c[{m}][{ci}]: {e}"))?;
                    let s_beta_c = s_beta
                        .subspan(r_abs * beta_row_b, cr * beta_row_b)
                        .map_err(|e| format!("packed gdp s_beta_c[{m}][{ci}]: {e}"))?;
                    let s_o_c = s_o
                        .subspan(r_abs * o_row_b, cr * o_row_b)
                        .map_err(|e| format!("packed gdp s_o_c[{m}][{ci}]: {e}"))?;
                    let s_q = g_sc.take(GDP_DK, h * chunk_rows, 4)?;
                    let s_k = g_sc.take(GDP_DK, GDP_HOUSEHOLDER * h * chunk_rows, 4)?;
                    let s_v = g_sc.take(GDP_DV, GDP_HOUSEHOLDER * h * chunk_rows, 4)?;

                    let prep_after = if prev_chunk.is_empty() {
                        n_wqkv.clone()
                    } else {
                        prev_chunk.clone()
                    };
                    let prep_step = lower_preps(
                        gdp_geom,
                        chunk_rows,
                        bg_conv_side,
                        s_qkv_c,
                        gw.conv_w,
                        ctrl.s_gdp_slots[m][gdp_idx][ci],
                        s_q,
                        s_k,
                        s_v,
                        bg.conv,
                    )
                    .map_err(|e| e.to_string())?;
                    let n_prep =
                        push_gdp_step(launcher, &prep_step, prep_after, g_nodes, on_pinned)?;

                    let mut grid_after = n_prep;
                    grid_after.extend_from_slice(&n_gate);
                    let grid_step = lower_grid(
                        gdp_geom,
                        chunk_rows,
                        1,
                        bg.slots,
                        s_q,
                        s_k,
                        s_v,
                        s_eg_c,
                        s_beta_c,
                        ctrl.s_gdp_curs[m][ci],
                        ctrl.s_val_4,
                        bg.state,
                        kp,
                        p,
                        s_o_c,
                    )
                    .map_err(|e| e.to_string())?;
                    prev_chunk =
                        push_gdp_step(launcher, &grid_step, grid_after, g_nodes, on_pinned)?;
                }
                all_grid_tails.extend(prev_chunk);
            }

            // 3. Shared stateless `gdp_post` + `wo` ONCE across all `total_rows`.
            let post_step = lower_post(
                gdp_geom,
                total_rows,
                out_dim,
                0,
                s_o,
                s_z,
                gw.o_norm,
                s_core,
            )
            .map_err(|e| e.to_string())?;
            let n_post =
                push_gdp_step(launcher, &post_step, all_grid_tails, g_nodes, on_pinned)?;
            let (wo_scale, n_wo) = emit_update_product(
                launcher, gp.proj_precision, [total_rows, out_dim, d], [s_core, gw.wo, s_u], gw.wo_scale, &n_post, g_sc, g_nodes,
            )?;
            (s_u, wo_scale, gw.mixer_write_logit, gw.mixer_retention_logit, n_wo)
        }
        MixerWeightsPlan::SparseMqa(sp) => {
            let sw = sp.bind(
                arena_base
                    .subspan(blk_plan.mixer_slice.offset, sp.total_bytes)
                    .map_err(|e| e.to_string())?,
            )?;
            let sp_idx = *sparse_index_of_block
                .get(&blk_plan.block_idx)
                .ok_or_else(|| {
                    format!(
                        "missing Sparse MQA state index for block {}",
                        blk_plan.block_idx
                    )
                })?;

            let sharing = bound_lanes[0].sparse[sp_idx].sharing;
            for (m, bl) in bound_lanes.iter().enumerate().skip(1) {
                if bl.sparse[sp_idx].sharing != sharing {
                    return Err(format!(
                        "Sparse MQA block {} sharing mismatch between slice 0 and slice {m}",
                        blk_plan.block_idx
                    ));
                }
            }

            let rd_logit = sw
                .mixer_read_logit
                .ok_or("trunk Sparse MQA missing mixer_read_logit")?;
            let wr_logit = sw
                .mixer_write_logit
                .ok_or("trunk Sparse MQA missing mixer_write_logit")?;
            let ret_logit = sw
                .mixer_retention_logit
                .ok_or("trunk Sparse MQA missing mixer_retention_logit")?;

            let h_q = dsa_geom.q_heads;
            let h_idx = dsa_geom.idx_heads;

            let s_u = g_sc.take(d, total_rows, 2)?;
            let s_q = g_sc.take(h_q * DSA_HEAD_DIM, total_rows, 2)?;
            let s_ki = g_sc.take(DSA_HEAD_DIM, total_rows, 2)?;
            let s_vi = g_sc.take(DSA_HEAD_DIM, total_rows, 2)?;
            let s_ao = g_sc.take(h_q * DSA_HEAD_DIM, total_rows, 2)?;

            // 1. Shared WresReadNorm + attention QKV projections ONCE across `total_rows`. A block
            //    without an index scan may already have its input in FP8 alone.
            let qkv = [s_q, s_ki, s_vi];
            let input = match pre_h_mixer.take() {
                Some(ready) => ready,
                None => MixerInput::read(
                    launcher, on_pinned, MixerFormats::of(sp.proj_precision == DensePrecision::Fp8, sp.indexer.is_some()),
                    [d, s, total_rows], norm_eps, [block_in, rd_logit, sw.mixer_norm_w],
                    block_in_tails, g_sc, g_nodes,
                )?,
            };
            let qkv_tails = emit_sparse_qkv(
                launcher, on_pinned, false, total_rows, d, h_q, sp.proj_precision, &input, sw, qkv, &input.deps, g_sc, g_nodes,
            )?;
            let rn_deps = input.deps.clone();

            // 2. Shared indexer projections ONCE across `total_rows` (for Full blocks).
            let shared_idx_proj = if !matches!(sharing, DsaSharing::Shared) {
                let idx_p = sp
                    .indexer
                    .as_ref()
                    .ok_or("Full Sparse MQA missing IndexerWeightsPlan")?;
                let idx_w = sw
                    .indexer
                    .ok_or("Full Sparse MQA missing IndexerWeightSpans")?;
                let s_h = input.rows()?;
                let s_qin = g_sc.take(d, total_rows, 2)?;
                let s_iq_raw = g_sc.take(h_idx * DSA_IDX_HEAD_DIM, total_rows, 2)?;
                let s_ik_raw = g_sc.take(DSA_IDX_HEAD_DIM, total_rows, 2)?;
                let s_iw_raw = g_sc.take(idx_p.weights_proj_pad_rows, total_rows, 2)?;

                let ln_step = lower_layernorm(
                    dsa_geom,
                    total_rows,
                    s_h,
                    idx_w.q_input_norm_w,
                    idx_w.q_input_norm_b,
                    s_qin,
                )
                .map_err(|e| e.to_string())?;
                let n_ln =
                    push_dsa_step(launcher, &ln_step, rn_deps.clone(), g_nodes, on_pinned)?;

                let mut idx_proj_tails = Vec::new();
                idx_proj_tails.extend(emit_bf16_nk_rows(
                    total_rows,
                    d,
                    h_idx * DSA_IDX_HEAD_DIM,
                    [s_qin, idx_w.wq_b, s_iq_raw],
                    &n_ln,
                    g_nodes,
                )?);
                idx_proj_tails.extend(emit_bf16_nk_rows(
                    total_rows,
                    d,
                    DSA_IDX_HEAD_DIM,
                    [s_h, idx_w.wk, s_ik_raw],
                    &rn_deps,
                    g_nodes,
                )?);
                idx_proj_tails.extend(emit_bf16_nk_rows(
                    total_rows,
                    d,
                    idx_p.weights_proj_pad_rows,
                    [s_h, idx_w.weights_proj_pad, s_iw_raw],
                    &rn_deps,
                    g_nodes,
                )?);
                Some((
                    idx_p.weights_proj_pad_rows,
                    idx_w,
                    s_iq_raw,
                    s_ik_raw,
                    s_iw_raw,
                    idx_proj_tails,
                ))
            } else {
                None
            };

            // 3. Per-slice stateful indexer prep + scan(ctx_bucket_m) + sparse attention.
            let opos_row_b = u64::from(dsa_geom.topk) * 4;
            let iq_raw_row_b = u64::from(h_idx * DSA_IDX_HEAD_DIM) * 2;
            let ik_raw_row_b = u64::from(DSA_IDX_HEAD_DIM) * 2;
            let q_row_b = u64::from(h_q * DSA_HEAD_DIM) * 2;
            let kv_row_b = u64::from(DSA_HEAD_DIM) * 2;
            let ao_row_b = u64::from(h_q * DSA_HEAD_DIM) * 2;

            let mut all_attn_tails = Vec::with_capacity(slices.len());

            for (m, sl) in slices.iter().enumerate() {
                let bs = bound_lanes[m].sparse[sp_idx];
                let cache = bs.cache;
                let ro = u64::from(sl.row_offset);
                let rc = u64::from(sl.row_count);
                let s_out_pos_m = s_out_pos
                    .subspan(ro * opos_row_b, rc * opos_row_b)
                    .map_err(|e| format!("packed sparse s_out_pos[{m}]: {e}"))?;
                push_unique_span(g_reuse, g_seen, s_out_pos_m);

                let idx_tails_m = if let Some((
                    w_stride,
                    idx_w,
                    s_iq_raw,
                    s_ik_raw,
                    s_iw_raw,
                    ref proj_tails,
                )) = shared_idx_proj
                {
                    let idx_k_cache = cache
                        .idx_k_cache
                        .ok_or("Full Sparse MQA missing idx_k_cache")?;
                    let iw_raw_row_b = u64::from(w_stride) * 2;
                    let s_iq_raw_m = s_iq_raw
                        .subspan(ro * iq_raw_row_b, rc * iq_raw_row_b)
                        .map_err(|e| format!("packed idx s_iq_raw[{m}]: {e}"))?;
                    let s_ik_raw_m = s_ik_raw
                        .subspan(ro * ik_raw_row_b, rc * ik_raw_row_b)
                        .map_err(|e| format!("packed idx s_ik_raw[{m}]: {e}"))?;
                    let s_iw_raw_m = s_iw_raw
                        .subspan(ro * iw_raw_row_b, rc * iw_raw_row_b)
                        .map_err(|e| format!("packed idx s_iw_raw[{m}]: {e}"))?;

                    let q_el = if dsa_geom.is_fp8_indexer() { 1u64 } else { 2u64 };
                    let s_iq_m = g_sc.take(DSA_IDX_HEAD_DIM, h_idx * sl.row_count, q_el)?;
                    let s_weff_m = g_sc.take(64, sl.row_count, 4)?;

                    let prep = lower_idx_prep(
                        dsa_geom,
                        sl.row_count,
                        w_stride,
                        cache.max_len,
                        0,
                        s_iq_raw_m,
                        s_ik_raw_m,
                        s_iw_raw_m,
                        idx_w.k_norm_w,
                        idx_w.k_norm_b,
                        ctrl.s_cur_4[m],
                        s_iq_m,
                        s_weff_m,
                        idx_k_cache,
                        cache.idx_k_scale,
                    )
                    .map_err(|e| e.to_string())?;
                    push_unique_span(g_reuse, g_seen, idx_k_cache);
                    if let Some(iks) = cache.idx_k_scale {
                        push_unique_span(g_reuse, g_seen, iks);
                    }
                    let mut cur_after =
                        push_dsa_step(launcher, &prep, proj_tails.clone(), g_nodes, on_pinned)?;

                    let active_keys_m = sl.ctx_bucket.min(cache.max_len);
                    // The lane's own bucket decides rounding and stages, so a packed row selects
                    // the positions it selects alone.
                    let scan_steps = decode_indexer_scan(
                        dsa_geom,
                        sl.row_count,
                        active_keys_m,
                        dsa_geom.decode_raw_bf16(active_keys_m),
                        s_iq_m,
                        s_weff_m,
                        cache,
                        ctrl.s_cur_4[m],
                        s_out_pos_m,
                        g_sc,
                        |sp| push_unique_span(g_reuse, g_seen, sp),
                    )?;
                    for step in &scan_steps {
                        cur_after = push_dsa_step(launcher, step, cur_after, g_nodes, on_pinned)?;
                    }
                    cur_after
                } else {
                    Vec::new()
                };

                push_unique_span(g_reuse, g_seen, cache.k_cache);
                push_unique_span(g_reuse, g_seen, cache.v_cache);
                if let Some(kvs) = cache.kv_scale {
                    push_unique_span(g_reuse, g_seen, kvs);
                }

                let s_q_m = s_q
                    .subspan(ro * q_row_b, rc * q_row_b)
                    .map_err(|e| format!("packed attn s_q[{m}]: {e}"))?;
                let s_ki_m = s_ki
                    .subspan(ro * kv_row_b, rc * kv_row_b)
                    .map_err(|e| format!("packed attn s_ki[{m}]: {e}"))?;
                let s_vi_m = s_vi
                    .subspan(ro * kv_row_b, rc * kv_row_b)
                    .map_err(|e| format!("packed attn s_vi[{m}]: {e}"))?;
                let s_ao_m = s_ao
                    .subspan(ro * ao_row_b, rc * ao_row_b)
                    .map_err(|e| format!("packed attn s_ao[{m}]: {e}"))?;

                let s_kg = g_sc.take(DSA_HEAD_DIM, dsa_geom.topk * sl.row_count, 2)?;
                let s_vg = g_sc.take(DSA_HEAD_DIM, dsa_geom.topk * sl.row_count, 2)?;
                let s_sc = g_sc.take(dsa_geom.topk, h_q * sl.row_count, 4)?;
                let s_p = g_sc.take(dsa_geom.topk, h_q * sl.row_count, 2)?;
                let s_st = g_sc.take(64, 2 * h_q * sl.row_count, 4)?;
                let s_aop = g_sc.take(DSA_HEAD_DIM, h_q * sl.row_count, 4)?;

                let attn_steps = lower_sparse_attention(
                    dsa_geom,
                    sl.row_count,
                    0,
                    s_q_m,
                    s_ki_m,
                    s_vi_m,
                    &cache,
                    ctrl.s_cur_4[m],
                    s_out_pos_m,
                    s_kg,
                    s_vg,
                    s_sc,
                    s_p,
                    s_st,
                    s_aop,
                    s_ao_m,
                )
                .map_err(|e| e.to_string())?;

                let mut attn_after = qkv_tails.clone();
                attn_after.extend_from_slice(&idx_tails_m);
                for step in &attn_steps {
                    attn_after = push_dsa_step(launcher, step, attn_after, g_nodes, on_pinned)?;
                }
                all_attn_tails.extend(attn_after);
            }

            // 4. Shared stateless `wo` ONCE across all `total_rows`.
            let (wo_scale, n_wo) = emit_update_product(
                launcher, sp.proj_precision, [total_rows, h_q * DSA_HEAD_DIM, d], [s_ao, sw.wo, s_u], sw.wo_scale, &all_attn_tails, g_sc, g_nodes,
            )?;
            (s_u, wo_scale, wr_logit, ret_logit, n_wo)
        }
    })
}

/// Estimates logical nodes and transient scratch bytes for one packed trunk block across all `M`
/// slices (using each slice's own `ctx_bucket_m` and GDP chunk count).
#[allow(clippy::too_many_arguments)]
pub(super) fn estimate_packed_block_cost(
    spec: &NemoChonkSpec,
    blk_plan: &StageBlockPlan,
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    v2_weights: &BTreeMap<usize, (MoeWeightSpans, V2Fp8WeightSpans)>,
    key: &PackedProgramKey,
    ctrl: &PackedCtrlLayout,
    total_rows: u32,
    wants_sram: bool,
    use_wide_moe: bool,
) -> (usize, u64, bool) {
    let d = u64::from(spec.dim as u32);
    let r = u64::from(total_rows);
    let slices = key.slices();

    let (m_nodes, m_bytes) = match &blk_plan.mixer {
        MixerWeightsPlan::Gdp(gp) => {
            let h = u64::from(gdp_geom.heads);
            let conv_dim = u64::from(gdp_geom.conv_channels);
            let out_dim = h * u64::from(GDP_DV);
            let mut n = 8usize;
            for chunks in &ctrl.slice_gdp_chunks {
                n += 1 + 2 * chunks.len();
            }
            let bytes = (d * r * 2) * 2
                + conv_dim * r * 2
                + out_dim * r * 4
                + u64::from(gp.decay_pad_rows + gp.beta_pad_rows) * r * 2
                + 64 * r * 4 * (1 + u64::from(GDP_HOUSEHOLDER))
                + u64::from(GDP_DK) * h * r * 4 * (1 + u64::from(GDP_HOUSEHOLDER))
                + u64::from(GDP_DV) * h * r * 4 * (1 + u64::from(GDP_HOUSEHOLDER))
                + (256 << 10) * (slices.len() as u64);
            (n, bytes)
        }
        MixerWeightsPlan::SparseMqa(sp) => {
            let h_q = u64::from(dsa_geom.q_heads);
            let topk = u64::from(dsa_geom.topk);
            let mut n = 8usize;
            let mut bytes = (d * r * 2) * 3 + h_q * u64::from(DSA_HEAD_DIM) * r * 4;
            for sl in slices {
                let rs = u64::from(sl.row_count);
                if sp.indexer.is_some() {
                    let (scan_nodes, scan_bytes) =
                        estimate_scan_cost(dsa_geom, sl.ctx_bucket, sl.row_count);
                    n += scan_nodes + 1;
                    bytes += scan_bytes + (4 << 20);
                }
                n += 6 + 2 * (sl.row_count as usize);
                bytes += u64::from(DSA_HEAD_DIM) * topk * rs * 4
                    + topk * h_q * rs * 6
                    + h_q * u64::from(DSA_HEAD_DIM) * rs * 4
                    + (512 << 10);
            }
            (n, bytes)
        }
    };

    let (fp8_nodes, fp8_bytes) = fp8_mixer_cost(blk_plan, gdp_geom, dsa_geom, d as u32, total_rows);
    let (f_nodes, f_bytes, embed_v2) =
        estimate_ffn_cost(blk_plan, dense_cfgs, moe_cfgs, v2_weights, total_rows, wants_sram, use_wide_moe);
    (m_nodes + fp8_nodes + f_nodes + 4, m_bytes + fp8_bytes + f_bytes + (512 << 10), embed_v2)
}
