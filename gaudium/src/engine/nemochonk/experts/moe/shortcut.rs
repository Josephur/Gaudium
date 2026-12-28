//! The nodes of an expert block of the trunk.

use super::MAX_MOE_CHUNK_ROWS;
use super::config::{MoeBlockConfig, MoeScratchLayout};
use super::stages::{
    emit_routed_moe_core, emit_shared_bf16_core, RoutedCoreParams, RoutedCoreScratch,
    RoutedCoreWeights,
};
use crate::engine::nemochonk::experts::dense::emit_fp8_nk_rows;
use crate::engine::nemochonk::experts::direct_kernels::{space_1d, space_2d, KernelLauncher, K};
use crate::engine::nemochonk::experts::weights::{DensePrecision, MoeWeightSpans, SpanSlice};
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::{Node, Operation};

/// Emits the complete Shortcut Latent MoE block DAG for `rows` tokens (`rows >= 1`).
///
/// - `r_block_in`: `BlockInput` wide residual streams `[dim, S, rows]` BF16 (read by shortcut routed branch).
/// - `r_post_mixer`: `PostMixer` wide residual streams `[dim, S, rows]` BF16 (read by shared expert and updated by writer).
/// - `r_out`: `BlockOutput` wide residual streams `[dim, S, rows]` BF16 (disjoint from `r_post_mixer`).
///
/// Returns the node indices of the final wide-residual write step(s).
#[allow(clippy::too_many_arguments)]
pub fn emit_shortcut_moe(
    launcher: &dyn KernelLauncher,
    cfg: &MoeBlockConfig,
    weights: &MoeWeightSpans,
    r_block_in: Span,
    r_post_mixer: Span,
    r_out: Span,
    scratch: Span,
    rows: u32,
    block_in_deps: &[usize],
    post_mixer_deps: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    if rows == 0 {
        return Err("emit_shortcut_moe requires rows > 0".into());
    }
    if r_post_mixer.overlaps(r_out) {
        return Err("emit_shortcut_moe requires disjoint r_post_mixer and r_out buffers".into());
    }
    let chunk_rows = rows.min(MAX_MOE_CHUNK_ROWS);
    let sc = MoeScratchLayout::plan(cfg, chunk_rows)?;
    if scratch.bytes() < sc.total_bytes {
        return Err(format!(
            "MoE block {} scratch too small: have {} B, need {} B for {rows} rows",
            cfg.block_idx,
            scratch.bytes(),
            sc.total_bytes
        ));
    }
    let row_stream_bytes = u64::from(cfg.dim) * u64::from(cfg.num_streams) * 2;
    let need_stream_bytes = row_stream_bytes * u64::from(rows);
    for (name, sp) in [
        ("r_block_in", r_block_in),
        ("r_post_mixer", r_post_mixer),
        ("r_out", r_out),
    ] {
        if sp.bytes() != need_stream_bytes {
            return Err(format!(
                "MoE block {} {name} bytes {} != expected {need_stream_bytes}",
                cfg.block_idx,
                sp.bytes()
            ));
        }
    }

    let mut prev_chunk_done: Vec<usize> = Vec::new();
    let mut final_nodes = Vec::new();
    let mut row0 = 0u32;
    while row0 < rows {
        let t = (rows - row0).min(MAX_MOE_CHUNK_ROWS);
        let sc_t = MoeScratchLayout::plan(cfg, t)?;
        let span_off = u64::from(row0) * row_stream_bytes;
        let span_len = u64::from(t) * row_stream_bytes;
        let sub_bi = r_block_in.subspan(span_off, span_len).map_err(|e| e.to_string())?;
        let sub_pm = r_post_mixer.subspan(span_off, span_len).map_err(|e| e.to_string())?;
        let sub_out = r_out.subspan(span_off, span_len).map_err(|e| e.to_string())?;

        let mut bi_deps = block_in_deps.to_vec();
        bi_deps.extend_from_slice(&prev_chunk_done);
        let mut pm_deps = post_mixer_deps.to_vec();
        pm_deps.extend_from_slice(&prev_chunk_done);

        let done = emit_shortcut_moe_chunk(
            launcher, cfg, weights, &sc_t, sub_bi, sub_pm, sub_out, scratch, t, &bi_deps, &pm_deps,
            nodes,
        )?;
        prev_chunk_done = vec![done];
        final_nodes.push(done);
        row0 += t;
    }
    Ok(final_nodes)
}

#[allow(clippy::too_many_arguments)]
fn emit_shortcut_moe_chunk(
    launcher: &dyn KernelLauncher,
    cfg: &MoeBlockConfig,
    w: &MoeWeightSpans,
    sc: &MoeScratchLayout,
    r_block_in: Span,
    r_post_mixer: Span,
    r_out: Span,
    scratch: Span,
    t: u32,
    bi_deps: &[usize],
    pm_deps: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    let bind = |sl: SpanSlice| sl.bind(scratch);
    let h_shortcut = bind(sc.h_shortcut)?;
    let u_routed = bind(sc.u_routed)?;
    let h_shared = bind(sc.h_shared)?;
    let sh_h = bind(sc.sh_h)?;
    let sh_a = bind(sc.sh_a)?;
    let u_shared = bind(sc.u_shared)?;

    let d = cfg.dim;
    let s = cfg.num_streams;
    let d_sh = cfg.shared_hidden_dim;

    // 1. Shortcut wide-read + pre-norm from BlockInput.
    let l_sc_rn = launcher.launch(
        K::NcWresReadNorm,
        &[
            (r_block_in, &[d, s, t]),
            (w.shortcut_read_logit, &[s]),
            (w.shortcut_norm_w, &[d]),
            (h_shortcut, &[d, t]),
        ],
        &[cfg.norm_eps.to_bits()],
        space_1d(t)?,
    )?;
    let n_sc_rn = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_sc_rn), after: bi_deps.to_vec() });

    // 2..6. Shared routed MXFP4 core.
    let n_up = emit_routed_moe_core(
        launcher,
        &RoutedCoreParams {
            dim: cfg.dim,
            num_experts: cfg.num_experts,
            top_k: cfg.top_k,
            latent_dim: cfg.latent_dim,
            expert_hidden_dim: cfg.expert_hidden_dim,
            routed_scale: cfg.routed_scale,
            clamp_scale: cfg.clamp_scale,
            norm_eps: cfg.norm_eps,
            router_flags: cfg.router_flags(),
            w1_extents: cfg.weights_plan.w1_extents,
            w2_extents: cfg.weights_plan.w2_extents,
        },
        &RoutedCoreWeights {
            gate_w: w.gate_w,
            router_biases: w.router_biases,
            down_proj_w: w.down_proj_w,
            down_proj_scale: w.down_proj_scale,
            latent_norm_w: w.latent_norm_w,
            up_proj_w: w.up_proj_w,
            up_proj_scale: w.up_proj_scale,
            w1_codes: w.w1_codes,
            w1_scales: w.w1_scales,
            w2_codes: w.w2_codes,
            w2_scales: w.w2_scales,
        },
        &RoutedCoreScratch {
            logits: bind(sc.logits)?,
            ids: bind(sc.ids)?,
            rw: bind(sc.rw)?,
            plan: bind(sc.plan)?,
            down_fp8: sc.down_fp8.map(bind).transpose()?,
            down_sx: sc.down_sx.map(bind).transpose()?,
            down_raw: sc.down_raw.map(bind).transpose()?,
            z_lat: bind(sc.z_lat)?,
            act: bind(sc.act)?,
            y_exp: bind(sc.y_exp)?,
            y_lat: bind(sc.y_lat)?,
            y_lat_norm: bind(sc.y_lat_norm)?,
            up_fp8: sc.up_fp8.map(bind).transpose()?,
            up_sx: sc.up_sx.map(bind).transpose()?,
            up_raw: sc.up_raw.map(bind).transpose()?,
            u_routed,
        },
        h_shortcut,
        t,
        &[n_sc_rn],
        nodes,
    )?;

    // 7..8. Shared expert branch + fused wide-residual write2 (BF16 or Gaudi 2 FP8-143).
    match cfg.shared_precision {
        DensePrecision::Bf16 => {
            let l_sh_rn = launcher.launch(
                K::NcWresReadNorm,
                &[
                    (r_post_mixer, &[d, s, t]),
                    (w.ffn_read_logit, &[s]),
                    (w.ffn_norm_w, &[d]),
                    (h_shared, &[d, t]),
                ],
                &[cfg.norm_eps.to_bits()],
                space_1d(t)?,
            )?;
            let n_sh_rn = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_sh_rn), after: pm_deps.to_vec() });

            let n_sh2 = emit_shared_bf16_core(
                launcher,
                d,
                d_sh,
                cfg.clamp_scale,
                h_shared,
                w.shared_w1,
                w.shared_w2,
                sh_h,
                sh_a,
                u_shared,
                t,
                &[n_sh_rn],
                nodes,
            )?;

            let mut wr_deps = n_up;
            wr_deps.extend(n_sh2);
            let l_wr = launcher.launch(
                K::NcWresWrite2,
                &[
                    (r_post_mixer, &[d, s, t]),
                    (u_routed, &[d, t]),
                    (u_shared, &[d, t]),
                    (w.ffn_write_logit, &[s]),
                    (w.ffn_retention_logit, &[s]),
                    (r_out, &[d, s, t]),
                ],
                &[cfg.max_forget.to_bits()],
                space_2d(d / 128, t)?,
            )?;
            let n_wr = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_wr), after: wr_deps });
            Ok(n_wr)
        }
        DensePrecision::Fp8 => {
            let sh_sx = sc.sh_sx.ok_or("FP8 MoeScratchLayout missing sh_sx")?.bind(scratch)?;
            let sh_sa = sc.sh_sa.ok_or("FP8 MoeScratchLayout missing sh_sa")?.bind(scratch)?;
            let sh_w1_sc = w.shared_w1_scale.ok_or("FP8 MoE missing shared_w1_scale")?;
            let sh_w2_sc = w.shared_w2_scale.ok_or("FP8 MoE missing shared_w2_scale")?;

            let l_sh_rn = launcher.launch(
                K::NcWresReadNormFp8,
                &[
                    (r_post_mixer, &[d, s, t]),
                    (w.ffn_read_logit, &[s]),
                    (w.ffn_norm_w, &[d]),
                    (h_shared, &[d, t]),
                    (sh_sx, &[64, t]),
                ],
                &[cfg.norm_eps.to_bits()],
                space_1d(t)?,
            )?;
            let n_sh_rn = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_sh_rn), after: pm_deps.to_vec() });

            let n_sh1 = emit_fp8_nk_rows(t, d, d_sh, [h_shared, w.shared_w1, sh_h], &[n_sh_rn], nodes)?;
            let l_sh_act = launcher.launch(
                K::NcRelu2Fp8,
                &[
                    (sh_h, &[d_sh, t]),
                    (sh_w1_sc, &[d_sh]),
                    (sh_sx, &[64, t]),
                    (sh_a, &[d_sh, t]),
                    (sh_sa, &[64, t]),
                ],
                &[cfg.clamp_scale.to_bits()],
                space_1d(t)?,
            )?;
            let n_sh_act = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_sh_act), after: n_sh1 });

            let n_sh2 = emit_fp8_nk_rows(t, d_sh, d, [sh_a, w.shared_w2, u_shared], &[n_sh_act], nodes)?;

            let mut wr_deps = n_up;
            wr_deps.extend(n_sh2);
            let l_wr = launcher.launch(
                K::NcWresWrite2S,
                &[
                    (r_post_mixer, &[d, s, t]),
                    (u_routed, &[d, t]),
                    (u_shared, &[d, t]),
                    (sh_w2_sc, &[d]),
                    (sh_sa, &[64, t]),
                    (w.ffn_write_logit, &[s]),
                    (w.ffn_retention_logit, &[s]),
                    (r_out, &[d, s, t]),
                ],
                &[cfg.max_forget.to_bits()],
                space_2d(d / 128, t)?,
            )?;
            let n_wr = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_wr), after: wr_deps });
            Ok(n_wr)
        }
    }
}
