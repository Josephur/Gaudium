//! The mixer of one block inside a writing program.

use super::helpers::push_gdp_step;
use super::layout::UnifiedCtrlLayout;
use super::residual::MixerUpdate;
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{
    emit_sparse_steps, lower_decode_indexer, push_unique_span, DecodeProgramKey, MixerFormats, MixerInput, PinnedLauncher,
};
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::residual_write::emit_update_product;
use crate::engine::nemochonk::cards::stage_loader::{MixerWeightsPlan, StageBlockPlan};
use crate::engine::nemochonk::experts::moe::emit_bf16_nk_rows;
use crate::engine::nemochonk::experts::weights::DensePrecision;
use crate::engine::nemochonk::recurrent::{
    lower_gate_strided, lower_grid, lower_post, lower_preps, GdpGeometry, GDP_DK, GDP_DV,
    GDP_HOUSEHOLDER,
};
use crate::engine::nemochonk::sparse::{
    lower_sparse_attention_decode, lower_sparse_attention_tiled_wave, DsaAttnDecodeWork,
    DsaAttnTiledWork, DsaGeometry, DSA_HEAD_DIM,
};
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::{arena::Span, packets::dag::Node};
use std::collections::{BTreeMap, BTreeSet};

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_block_mixer(
    launcher: &dyn PinnedLauncher,
    blk_plan: &StageBlockPlan,
    arena_base: Span,
    bound_lane: &BoundLaneState,
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    gdp_index_of_block: &BTreeMap<usize, usize>,
    sparse_index_of_block: &BTreeMap<usize, usize>,
    key: DecodeProgramKey,
    ctrl: &UnifiedCtrlLayout,
    d: u32,
    s: u32,
    sub_rows: u32,
    norm_eps: f32,
    block_in: Span,
    block_in_tails: &[usize],
    s_out_pos: Span,
    retained_query: Option<Span>,
    pre_h_mixer: &mut Option<MixerInput>,
    g_sc: &mut ScratchBump,
    g_nodes: &mut Vec<Node>,
    g_reuse: &mut Vec<Span>,
    g_seen: &mut BTreeSet<(u64, u64)>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<MixerUpdate, String> {
    Ok(match &blk_plan.mixer {
        MixerWeightsPlan::Gdp(gp) => {
            if retained_query.is_some() {
                return Err("cannot read a sparse query from a recurrent block".into());
            }
            let gw = gp.bind(
                arena_base
                    .subspan(blk_plan.mixer_slice.offset, gp.total_bytes)
                    .map_err(|e| e.to_string())?,
            )?;
            let gdp_idx = *gdp_index_of_block.get(&blk_plan.block_idx).ok_or_else(|| {
                format!("missing GDP state index for block {}", blk_plan.block_idx)
            })?;
            let bg = bound_lane.gdp[gdp_idx];
            let bg_conv_side = bg.conv_side();
            let kp = bg.kp.ok_or_else(|| {
                format!("GDP block {} missing grid kp buffer", blk_plan.block_idx)
            })?;
            let p = bg.p.ok_or_else(|| {
                format!("GDP block {} missing grid p buffer", blk_plan.block_idx)
            })?;

            let h = gdp_geom.heads;
            let conv_dim = gdp_geom.conv_channels;
            let out_dim = h * GDP_DV;

            let input = match pre_h_mixer.take() {
                Some(ready) => ready,
                None => MixerInput::read(
                    launcher, on_pinned, MixerFormats::of(gp.proj_precision == DensePrecision::Fp8, true),
                    [d, s, sub_rows], norm_eps, [block_in, gw.mixer_read_logit, gw.mixer_norm_w],
                    block_in_tails, g_sc, g_nodes,
                )?,
            };
            let (s_h, rn_deps) = (input.rows()?, input.deps.clone());

            let s_qkv = g_sc.take(conv_dim, sub_rows, 2)?;
            let s_z = g_sc.take(out_dim, sub_rows, 2)?;
            let s_dec = g_sc.take(gp.decay_pad_rows, sub_rows, 2)?;
            let s_beta_in = g_sc.take(gp.beta_pad_rows, sub_rows, 2)?;
            let s_eg = g_sc.take(64, sub_rows, 4)?;
            let s_beta = g_sc.take(64, GDP_HOUSEHOLDER * sub_rows, 4)?;
            let s_o = g_sc.take(GDP_DV, h * sub_rows, 4)?;
            let s_core = g_sc.take(out_dim, sub_rows, 2)?;
            let s_u = g_sc.take(d, sub_rows, 2)?;

            let mut proj_tails = Vec::new();
            match gp.proj_precision {
                DensePrecision::Bf16 => {
                    proj_tails.extend(emit_bf16_nk_rows(
                        sub_rows,
                        d,
                        conv_dim,
                        [s_h, gw.wqkv, s_qkv],
                        &rn_deps,
                        g_nodes,
                    )?);
                    proj_tails.extend(emit_bf16_nk_rows(
                        sub_rows,
                        d,
                        out_dim,
                        [s_h, gw.wo_gate, s_z],
                        &rn_deps,
                        g_nodes,
                    )?);
                }
                DensePrecision::Fp8 => {
                    let wqkv_sc = gw.wqkv_scale.ok_or("FP8 GDP missing wqkv_scale")?;
                    let wog_sc = gw.wo_gate_scale.ok_or("FP8 GDP missing wo_gate_scale")?;
                    let projs = [
                        (conv_dim, gw.wqkv, wqkv_sc, s_qkv),
                        (out_dim, gw.wo_gate, wog_sc, s_z),
                    ];
                    proj_tails.extend(input.emit_fp8_products(
                        launcher, on_pinned, sub_rows, d, &[&projs], &rn_deps, g_sc, g_nodes,
                    )?);
                }
            }
            proj_tails.extend(emit_bf16_nk_rows(
                sub_rows,
                d,
                gp.decay_pad_rows,
                [s_h, gw.w_decay_pad, s_dec],
                &rn_deps,
                g_nodes,
            )?);
            proj_tails.extend(emit_bf16_nk_rows(
                sub_rows,
                d,
                gp.beta_pad_rows,
                [s_h, gw.w_beta_pad, s_beta_in],
                &rn_deps,
                g_nodes,
            )?);

            for sp in [bg.conv, bg.state, kp, p] {
                push_unique_span(g_reuse, g_seen, sp);
            }

            // 1. Single `gdp_gate` across all `sub_rows`.
            let gate_step = lower_gate_strided(
                gdp_geom,
                sub_rows,
                gp.decay_pad_rows,
                gp.beta_pad_rows,
                s_dec,
                s_beta_in,
                gw.a_log,
                gw.dt_bias,
                ctrl.s_gdp_slots[gdp_idx][0],
                s_eg,
                s_beta,
            )
            .map_err(|e| e.to_string())?;
            let mut step_after = proj_tails;
            step_after = push_gdp_step(
                launcher,
                &gate_step,
                step_after,
                g_nodes,
                on_pinned,
            )?;

            // 2. One or more sequential `gdp_preps + gdp_grid` chunks (`1` for `T <= conv_side`).
            let qkv_row_b = u64::from(conv_dim) * 2;
            let eg_row_b = 64u64 * 4;
            let beta_row_b = 64u64 * u64::from(GDP_HOUSEHOLDER) * 4;
            let o_row_b = u64::from(GDP_DV) * u64::from(h) * 4;
            for (ci, &(row_off, chunk_rows)) in ctrl.gdp_chunks.iter().enumerate() {
                let s_qkv_c = s_qkv
                    .subspan(u64::from(row_off) * qkv_row_b, u64::from(chunk_rows) * qkv_row_b)
                    .map_err(|e| e.to_string())?;
                let s_eg_c = s_eg
                    .subspan(u64::from(row_off) * eg_row_b, u64::from(chunk_rows) * eg_row_b)
                    .map_err(|e| e.to_string())?;
                let s_beta_c = s_beta
                    .subspan(u64::from(row_off) * beta_row_b, u64::from(chunk_rows) * beta_row_b)
                    .map_err(|e| e.to_string())?;
                let s_o_c = s_o
                    .subspan(u64::from(row_off) * o_row_b, u64::from(chunk_rows) * o_row_b)
                    .map_err(|e| e.to_string())?;
                let s_q = g_sc.take(GDP_DK, h * chunk_rows, 4)?;
                let s_k = g_sc.take(GDP_DK, GDP_HOUSEHOLDER * h * chunk_rows, 4)?;
                let s_v = g_sc.take(GDP_DV, GDP_HOUSEHOLDER * h * chunk_rows, 4)?;

                let prep_step = lower_preps(
                    gdp_geom,
                    chunk_rows,
                    bg_conv_side,
                    s_qkv_c,
                    gw.conv_w,
                    ctrl.s_gdp_slots[gdp_idx][ci],
                    s_q,
                    s_k,
                    s_v,
                    bg.conv,
                )
                .map_err(|e| e.to_string())?;
                step_after = push_gdp_step(
                    launcher,
                    &prep_step,
                    step_after,
                    g_nodes,
                    on_pinned,
                )?;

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
                    ctrl.s_gdp_curs[ci],
                    ctrl.s_val_4,
                    bg.state,
                    kp,
                    p,
                    s_o_c,
                )
                .map_err(|e| e.to_string())?;
                step_after = push_gdp_step(
                    launcher,
                    &grid_step,
                    step_after,
                    g_nodes,
                    on_pinned,
                )?;
            }

            // 3. Single `gdp_post` + `wo`.
            let post_step = lower_post(
                gdp_geom,
                sub_rows,
                out_dim,
                0,
                s_o,
                s_z,
                gw.o_norm,
                s_core,
            )
            .map_err(|e| e.to_string())?;
            step_after = push_gdp_step(
                launcher,
                &post_step,
                step_after,
                g_nodes,
                on_pinned,
            )?;
            let (wo_scale, n_wo) = emit_update_product(
                launcher, gp.proj_precision, [sub_rows, out_dim, d], [s_core, gw.wo, s_u], gw.wo_scale, &step_after, g_sc, g_nodes,
            )?;
            (s_u, wo_scale, gw.mixer_write_logit, gw.mixer_retention_logit, n_wo)
        }
        MixerWeightsPlan::SparseMqa(sp) => {
            let sw = sp.bind(
                arena_base
                    .subspan(blk_plan.mixer_slice.offset, sp.total_bytes)
                    .map_err(|e| e.to_string())?,
            )?;
            let sp_idx =
                *sparse_index_of_block.get(&blk_plan.block_idx).ok_or_else(|| {
                    format!(
                        "missing Sparse MQA state index for block {}",
                        blk_plan.block_idx
                    )
                })?;
            let bs = bound_lane.sparse[sp_idx];
            let cache = bs.cache;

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
            let s_u = g_sc.take(d, sub_rows, 2)?;
            let s_q = match retained_query {
                Some(query) => query,
                None => g_sc.take(h_q * DSA_HEAD_DIM, sub_rows, 2)?,
            };
            let s_ki = g_sc.take(DSA_HEAD_DIM, sub_rows, 2)?;
            let s_vi = g_sc.take(DSA_HEAD_DIM, sub_rows, 2)?;
            let s_ao = g_sc.take(h_q * DSA_HEAD_DIM, sub_rows, 2)?;

            push_unique_span(g_reuse, g_seen, cache.k_cache);
            push_unique_span(g_reuse, g_seen, cache.v_cache);
            if let Some(kvs) = cache.kv_scale {
                push_unique_span(g_reuse, g_seen, kvs);
            }

            let attn_steps = if sub_rows > 16 {
                let tq = 32.min(sub_rows);
                let need = DsaAttnTiledWork::bytes_needed(dsa_geom, tq, sub_rows);
                let sc_attn = g_sc.alloc(need)?;
                let aw = DsaAttnTiledWork::bind(sc_attn, dsa_geom, tq, sub_rows)
                    .map_err(|e| e.to_string())?;
                for sp in aw.reuse_spans() {
                    push_unique_span(g_reuse, g_seen, sp);
                }
                lower_sparse_attention_tiled_wave(
                    dsa_geom,
                    sub_rows,
                    0,
                    sub_rows,
                    true,
                    0,
                    s_q,
                    s_ki,
                    s_vi,
                    &cache,
                    ctrl.s_cur_4,
                    s_out_pos,
                    &aw,
                    s_ao,
                )
                .map_err(|e| e.to_string())?
            } else {
                let need = DsaAttnDecodeWork::bytes_needed(dsa_geom, sub_rows);
                let sc_attn = g_sc.alloc(need)?;
                let aw = DsaAttnDecodeWork::bind(sc_attn, dsa_geom, sub_rows)
                    .map_err(|e| e.to_string())?;
                lower_sparse_attention_decode(
                    dsa_geom,
                    sub_rows,
                    0,
                    s_q,
                    s_ki,
                    s_vi,
                    &cache,
                    ctrl.s_cur_4,
                    s_out_pos,
                    &aw,
                    s_ao,
                )
                .map_err(|e| e.to_string())?
            };

            let input = match pre_h_mixer.take() {
                Some(ready) => ready,
                None => MixerInput::read(
                    launcher, on_pinned, MixerFormats::of(sp.proj_precision == DensePrecision::Fp8, sp.indexer.is_some()),
                    [d, s, sub_rows], norm_eps, [block_in, rd_logit, sw.mixer_norm_w],
                    block_in_tails, g_sc, g_nodes,
                )?,
            };
            let idx_steps = lower_decode_indexer(
                dsa_geom, key, bs, sp, sw, input.bf16, ctrl.s_cur_4, s_out_pos, g_sc,
                |span| push_unique_span(g_reuse, g_seen, span),
            )?;
            let attn_after = emit_sparse_steps(
                launcher, dsa_geom, sub_rows, d, sp.proj_precision, input, sw, [s_q, s_ki, s_vi], idx_steps, attn_steps,
                g_sc, g_nodes, on_pinned,
            )?;
            let (wo_scale, n_wo) = emit_update_product(
                launcher, sp.proj_precision, [sub_rows, h_q * DSA_HEAD_DIM, d], [s_ao, sw.wo, s_u], sw.wo_scale, &attn_after, g_sc, g_nodes,
            )?;
            (s_u, wo_scale, wr_logit, ret_logit, n_wo)
        }
    })
}
