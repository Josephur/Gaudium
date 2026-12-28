//! The expert block of the drafter as nodes inside a larger program.

use super::mtp::{mtp_as_moe_cfg, mtp_as_moe_weights, WideMtpSchedule};
use super::plan::pick_pieces;
use super::plan_v2::{V2ScratchLayout, V2_SRAM_BANK_MAX_BYTES};
use super::steps_v2::{push, BankTurns, V2Steps};
use super::sram::{ExpertSramMap, ExpertSramUser, SramPhase};
use super::SRAM_BANK_BUDGET_BYTES;
use crate::engine::direct_dense;
use crate::engine::nemochonk::cards::fp8_linear::emit_fp8_linear_bf16;
use crate::engine::nemochonk::experts::direct_kernels::{
    space_1d, space_2d, space_3d_balanced, split_mxfp4_codes, KernelLauncher,
    K, MXFP4_FAST_NORMAL_FLAG, MXFP4_MME_ZERO_FLAG,
};
use crate::engine::nemochonk::experts::moe::{emit_bf16_nk_rows, emit_shared_fp8_bf16, MtpMoeConfig};
use crate::engine::nemochonk::experts::weights::{
    DensePrecision, LayoutCursor, MtpMoeWeightSpans, SpanSlice, V2Fp8WeightSpans,
};
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::packets::dag::{Node, Operation};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Gemm};
use std::collections::HashMap;

/// Emits one complete `T = 1` single-stream MTP MoE layer using **exact BF16 MXFP4**
/// (`mxfp4_deq_sel` into rotating 42 MiB SRAM banks + standard `Gemm::bf16` — ZERO `CompactTrain`,
/// ZERO `Routes`, ZERO HBM unpack traffic, bit-identical to `WideMtpSchedule`) **inline** into the
/// caller's `nodes` and `reuse` vectors so all 3 draft steps fuse into ONE single `PreparedDag`!
// TODO(rusty-bends-overhaul): every scratch slice fits within `scratch`, SRAM banks fit inside
// `sram_arena` without overlap, and every bank overwrite carries explicit WAR edges from all
// prior MME readers of that bank.
#[allow(clippy::too_many_arguments)]
pub fn emit_bf16_sram_mtp_moe_inline(
    launcher: &dyn KernelLauncher,
    cfg: &MtpMoeConfig,
    w: &MtpMoeWeightSpans,
    sram_arena: Span,
    unpack: Option<[Span; 2]>,
    scratch: Span,
    scales_normal: [bool; 2],
    x_block_in: Span,
    x_post_attn: Span,
    x_out: Span,
    after_block_in: &[usize],
    after_post_attn: &[usize],
    nodes: &mut Vec<Node>,
    reuse: &mut Vec<Span>,
) -> Result<usize, String> {
    if x_post_attn.overlaps(x_out) {
        return Err("emit_bf16_sram_mtp_moe_inline requires disjoint x_post_attn and x_out".into());
    }
    let rows = 1u32;
    let (d, e, kr, d_lat, d_exp, d_sh) = (
        cfg.dim,
        cfg.num_experts,
        cfg.top_k,
        cfg.latent_dim,
        cfg.expert_hidden_dim,
        cfg.shared_hidden_dim,
    );
    let p_w1 = pick_pieces(d_exp, d_lat, 2)?;
    let p_w2 = pick_pieces(d_lat, d_exp, 2)?;
    let hp1 = d_exp / p_w1;
    let hp2 = d_lat / p_w2;
    let w1_piece_bytes = u64::from(hp1) * u64::from(d_lat) * 2;
    let w2_piece_bytes = u64::from(hp2) * u64::from(d_exp) * 2;
    let exp_piece_bytes = w1_piece_bytes.max(w2_piece_bytes);
    let max_w_bank = (SRAM_BANK_BUDGET_BYTES / exp_piece_bytes) as u32;
    if max_w_bank == 0 {
        return Err(format!(
            "emit_bf16_sram_mtp_moe_inline piece {exp_piece_bytes} B exceeds {SRAM_BANK_BUDGET_BYTES} B"
        ));
    }
    let w_exp = if kr % 2 == 0 && max_w_bank >= 2 { 2u32 } else { 1u32 };
    let n_waves = kr / w_exp;
    let bank_bytes = (u64::from(w_exp) * exp_piece_bytes).next_multiple_of(CACHE_LINE);

    let mut sram_map = ExpertSramMap::new(sram_arena)?;
    let bank0 = sram_map.reserve(
        ExpertSramUser::Bf16Bank0,
        SramPhase::ExpertMoe,
        0,
        bank_bytes,
    )?;
    let bank1 = sram_map.reserve(
        ExpertSramUser::Bf16Bank1,
        SramPhase::ExpertMoe,
        bank_bytes,
        bank_bytes,
    )?;
    let banks = if let Some(pair) = unpack {
        super::banks::shared_banks(sram_arena, pair, [hp1, hp2], w_exp, bank_bytes)?
    } else {
        [bank0, bank1]
    };
    for b in banks {
        if !reuse.iter().any(|s| s.address() == b.address() && s.bytes() == b.bytes()) {
            reuse.push(b);
        }
    }

    let mut cur = LayoutCursor::new();
    let mut take = |bytes: u64| -> Result<Span, String> {
        let (offset, len) = cur.alloc(bytes)?;
        scratch
            .subspan(offset, len)
            .map_err(|err| format!("emit_bf16_sram_mtp_moe_inline scratch ({} B): {err}", scratch.bytes()))
    };
    let h_shortcut = take(u64::from(d) * 2)?;
    let logits = take(u64::from(e) * 4)?;
    let ids = take(u64::from(kr) * 4)?;
    let rw = take(u64::from(kr) * 4)?;
    let pos = take(u64::from(kr) * 4)?;
    let who = take(u64::from(n_waves) * 128)?;
    let routed_words = n_waves * (p_w1 + p_w2) * w_exp;
    let routed_dummy = take(u64::from(routed_words) * 4)?;
    let fp8_down = match cfg.proj_precision {
        DensePrecision::Bf16 => None,
        DensePrecision::Fp8 => Some((
            take(u64::from(d))?,
            take(64 * 4)?,
            take(u64::from(d_lat) * 2)?,
        )),
    };
    let z_lat = take(u64::from(d_lat) * 2)?;
    let mut h_bufs: [Option<Span>; 2] = [None; 2];
    for q in 0..p_w1 as usize {
        h_bufs[q] = Some(take(u64::from(kr) * u64::from(hp1) * 2)?);
    }
    let act_buf = take(u64::from(kr) * u64::from(d_exp) * 2)?;
    let yb = take(u64::from(p_w2) * u64::from(kr) * u64::from(hp2) * 2)?;
    let y_lat = take(u64::from(d_lat) * 2)?;
    let y_lat_norm = take(u64::from(d_lat) * 2)?;
    let fp8_up = match cfg.proj_precision {
        DensePrecision::Bf16 => None,
        DensePrecision::Fp8 => Some((
            take(u64::from(d_lat))?,
            take(64 * 4)?,
            take(u64::from(d) * 2)?,
        )),
    };
    let u_routed = take(u64::from(d) * 2)?;
    let h_shared = take(u64::from(d) * 2)?;
    let sh_h = take(u64::from(d_sh) * 2)?;
    let (sh_a, fp8_sh) = match cfg.proj_precision {
        DensePrecision::Bf16 => (take(u64::from(d_sh) * 2)?, None),
        DensePrecision::Fp8 => (
            take(u64::from(d_sh))?,
            Some((
                take(u64::from(d))?,
                take(64 * 4)?,
                take(64 * 4)?,
                take(u64::from(d) * 2)?,
            )),
        ),
    };
    let u_shared = take(u64::from(d) * 2)?;
    let u_sum = take(u64::from(d) * 2)?;

    // 1. Pre-norm + router + down_proj + NcRoute + NcWavePlan (sorts ids into ascending expert order!).
    let (routed_src, norm_w, rn_after) = if cfg.shortcut_moe {
        (
            x_block_in,
            w.shortcut_norm_w.ok_or("MTP shortcut_moe missing shortcut_norm_w")?,
            after_block_in,
        )
    } else {
        (x_post_attn, w.ffn_norm_w, after_post_attn)
    };
    let l_sc_rn = launcher.launch(
        K::GaRmsNorm,
        &[(routed_src, &[d, rows]), (norm_w, &[d]), (h_shortcut, &[d, rows])],
        &[cfg.norm_eps.to_bits()],
        space_1d(rows)?,
    )?;
    let n_sc_rn = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_sc_rn), after: rn_after.to_vec() });

    let router_ops = direct_dense::f32_rows(rows, d, e, BLayout::Nk, [h_shortcut, w.gate_w, logits])
        .map_err(|err| format!("mtp bf16-sram router f32_rows: {err:?}"))?;
    let mut n_router = Vec::with_capacity(router_ops.len());
    for op in router_ops {
        let idx = nodes.len();
        nodes.push(Node { op, after: vec![n_sc_rn] });
        n_router.push(idx);
    }
    let n_down = match cfg.proj_precision {
        DensePrecision::Bf16 => {
            emit_bf16_nk_rows(rows, d, d_lat, [h_shortcut, w.down_proj_w, z_lat], &[n_sc_rn], nodes)?
        }
        DensePrecision::Fp8 => {
            let (d_fp8, d_sx, d_raw) = fp8_down.ok_or("FP8 mtp_inline missing down scratch")?;
            emit_fp8_linear_bf16(
                launcher,
                rows,
                d,
                d_lat,
                h_shortcut,
                w.down_proj_w,
                w.down_proj_scale.ok_or("FP8 mtp_inline missing down_proj_scale")?,
                d_fp8,
                d_sx,
                d_raw,
                z_lat,
                &[n_sc_rn],
                nodes,
            )?
        }
    };

    let l_rt = launcher.launch(
        K::NcRoute,
        &[(logits, &[e, rows]), (w.router_biases, &[e]), (ids, &[kr, rows]), (rw, &[kr, rows])],
        &[kr, cfg.routed_scale.to_bits(), cfg.router_flags()],
        space_1d(rows)?,
    )?;
    let n_route = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_rt), after: n_router });

    let pack_wh = w_exp | (w_exp << 8) | (1u32 << 16);
    let pack_p = p_w1 | (p_w2 << 8);
    let l_pl = launcher.launch(
        K::NcWavePlan,
        &[
            (ids, &[kr, rows]),
            (pos, &[kr, rows]),
            (who, &[32, n_waves]),
            (routed_dummy, &[routed_words]),
        ],
        &[e, pack_wh, pack_p],
        space_1d(1)?,
    )?;
    let n_plan = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_pl), after: vec![n_route] });

    // 2. Overlapped BF16 w1 waves in rotating SRAM banks[0..2] (exact Mxfp4DeqSel + Gemm::bf16!).
    let (w1_lo, e1_lo, w1_hi, e1_hi) = split_mxfp4_codes(w.w1_codes, cfg.weights_plan.w1_extents)?;
    let (w2_lo, e2_lo, w2_hi, e2_hi) = split_mxfp4_codes(w.w2_codes, cfg.weights_plan.w2_extents)?;
    let nt1 = d_exp / 256;
    let nblk1 = d_lat / 32;
    let nt2 = d_lat / 256;
    let nblk2 = d_exp / 32;
    let w1_flags = if scales_normal[0] {
        MXFP4_FAST_NORMAL_FLAG | MXFP4_MME_ZERO_FLAG
    } else {
        0
    };
    let w2_flags = if scales_normal[1] {
        MXFP4_FAST_NORMAL_FLAG | MXFP4_MME_ZERO_FLAG
    } else {
        0
    };

    let mut prev_readers: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut w1_all_mme: Vec<usize> = Vec::with_capacity((p_w1 * kr) as usize);
    let mut bank_parity = 0usize;
    let h_row_bytes = u64::from(hp1) * 2;

    for q in 0..p_w1 {
        let p_q = w1_flags | p_w1 | ((q + 1) << 16);
        let h_base = h_bufs[q as usize].ok_or("missing h_buf")?;
        for wi in 0..n_waves {
            let bank = banks[bank_parity & 1];
            bank_parity += 1;
            let pitch = super::banks::pitch(bank, hp1, d_lat, w_exp)?;
            let who_w = who
                .subspan(u64::from(wi) * 128, u64::from(w_exp) * 4)
                .map_err(|err| format!("mtp bf16-sram who_w: {err}"))?;
            let l_deq = launcher.launch(
                K::Mxfp4DeqSel,
                &[
                    (w1_lo, &[256, d_lat / 2, nt1, e1_lo]),
                    (w1_hi, &[256, d_lat / 2, nt1, e1_hi]),
                    (w.w1_scales, &[256, nblk1, nt1, e]),
                    (who_w, &[w_exp]),
                    (bank, &[hp1, pitch, w_exp, 1]),
                ],
                &[p_q],
                space_3d_balanced(nt1 / p_w1, w_exp, nblk1)?,
            )?;
            let n_deq = nodes.len();
            let mut after_deq = prev_readers.remove(&bank.address()).unwrap_or_default();
            if after_deq.is_empty() {
                after_deq.push(n_plan);
            }
            nodes.push(Node { op: Operation::Tpc(l_deq), after: after_deq });

            let mut readers = Vec::with_capacity(w_exp as usize);
            for u in 0..w_exp {
                let s_idx = wi * w_exp + u;
                let b_sub = bank
                    .subspan(u64::from(u) * 2 * u64::from(hp1) * u64::from(pitch), w1_piece_bytes)
                    .map_err(|err| format!("mtp bf16-sram w1 b_sub: {err}"))?;
                let c_sub = h_base
                    .subspan(u64::from(s_idx) * h_row_bytes, h_row_bytes)
                    .map_err(|err| format!("mtp bf16-sram w1 c_sub: {err}"))?;
                let g = Gemm::bf16(
                    1,
                    d_lat,
                    hp1,
                    Bf16Matrix::new(z_lat.address(), z_lat.bytes(), d_lat),
                    Bf16Matrix::new(b_sub.address(), b_sub.bytes(), hp1),
                    Bf16Matrix::new(c_sub.address(), c_sub.bytes(), hp1),
                )
                .map_err(|err| format!("mtp bf16-sram w1 Gemm(1,{d_lat},{hp1}): {err:?}"))?;
                let mut mme_after = vec![n_deq];
                mme_after.extend_from_slice(&n_down);
                let nid = nodes.len();
                nodes.push(Node { op: Operation::Gemm(g), after: mme_after });
                readers.push(nid);
                w1_all_mme.push(nid);
            }
            prev_readers.insert(bank.address(), readers);
        }
    }

    // 3. Clamped ReLU^2 across all K expert rows.
    let l_relu = if p_w1 == 1 {
        let h0 = h_bufs[0].ok_or("missing h0")?;
        launcher.launch(
            K::NcRelu2,
            &[(h0, &[d_exp, kr]), (act_buf, &[d_exp, kr])],
            &[cfg.clamp_scale.to_bits()],
            space_2d(d_exp / 128, kr)?,
        )?
    } else {
        let h0 = h_bufs[0].ok_or("missing h0")?;
        let h1 = h_bufs[1].ok_or("missing h1")?;
        launcher.launch(
            K::NcRelu2P2,
            &[(h0, &[hp1, kr]), (h1, &[hp1, kr]), (act_buf, &[d_exp, kr])],
            &[cfg.clamp_scale.to_bits()],
            space_2d(d_exp / 128, kr)?,
        )?
    };
    let n_relu = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_relu), after: w1_all_mme });

    // 4. Overlapped BF16 w2 waves seamlessly continuing bank alternation.
    let mut w2_all_mme: Vec<usize> = Vec::with_capacity((p_w2 * kr) as usize);
    let act_row_bytes = u64::from(d_exp) * 2;
    let yb_row_bytes = u64::from(hp2) * 2;
    let yb_piece_bytes = u64::from(kr) * yb_row_bytes;

    for q in 0..p_w2 {
        let p_q = w2_flags | p_w2 | ((q + 1) << 16);
        for wi in 0..n_waves {
            let bank = banks[bank_parity & 1];
            bank_parity += 1;
            let pitch = super::banks::pitch(bank, hp2, d_exp, w_exp)?;
            let who_w = who
                .subspan(u64::from(wi) * 128, u64::from(w_exp) * 4)
                .map_err(|err| format!("mtp bf16-sram who_w2: {err}"))?;
            let l_deq = launcher.launch(
                K::Mxfp4DeqSel,
                &[
                    (w2_lo, &[256, d_exp / 2, nt2, e2_lo]),
                    (w2_hi, &[256, d_exp / 2, nt2, e2_hi]),
                    (w.w2_scales, &[256, nblk2, nt2, e]),
                    (who_w, &[w_exp]),
                    (bank, &[hp2, pitch, w_exp, 1]),
                ],
                &[p_q],
                space_3d_balanced(nt2 / p_w2, w_exp, nblk2)?,
            )?;
            let n_deq = nodes.len();
            let mut after_deq = prev_readers.remove(&bank.address()).unwrap_or_default();
            if after_deq.is_empty() {
                after_deq.push(n_plan);
            }
            nodes.push(Node { op: Operation::Tpc(l_deq), after: after_deq });

            let mut readers = Vec::with_capacity(w_exp as usize);
            for u in 0..w_exp {
                let s_idx = wi * w_exp + u;
                let a_sub = act_buf
                    .subspan(u64::from(s_idx) * act_row_bytes, act_row_bytes)
                    .map_err(|err| format!("mtp bf16-sram w2 a_sub: {err}"))?;
                let b_sub = bank
                    .subspan(u64::from(u) * 2 * u64::from(hp2) * u64::from(pitch), w2_piece_bytes)
                    .map_err(|err| format!("mtp bf16-sram w2 b_sub: {err}"))?;
                let c_sub = yb
                    .subspan(u64::from(q) * yb_piece_bytes + u64::from(s_idx) * yb_row_bytes, yb_row_bytes)
                    .map_err(|err| format!("mtp bf16-sram w2 c_sub: {err}"))?;
                let g = Gemm::bf16(
                    1,
                    d_exp,
                    hp2,
                    Bf16Matrix::new(a_sub.address(), a_sub.bytes(), d_exp),
                    Bf16Matrix::new(b_sub.address(), b_sub.bytes(), hp2),
                    Bf16Matrix::new(c_sub.address(), c_sub.bytes(), hp2),
                )
                .map_err(|err| format!("mtp bf16-sram w2 Gemm(1,{d_exp},{hp2}): {err:?}"))?;
                let nid = nodes.len();
                nodes.push(Node { op: Operation::Gemm(g), after: vec![n_deq, n_relu] });
                readers.push(nid);
                w2_all_mme.push(nid);
            }
            prev_readers.insert(bank.address(), readers);
        }
    }

    // 5. Routed combine + latent norm + up_proj, overlapped with shared expert + residual adds.
    let l_comb = launcher.launch(
        K::DirectMcombPieces,
        &[
            (yb, &[hp2, kr, p_w2]),
            (pos, &[kr, rows]),
            (rw, &[kr, rows]),
            (y_lat, &[d_lat, rows]),
        ],
        &[kr],
        space_1d(rows)?,
    )?;
    let n_comb = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_comb), after: w2_all_mme.clone() });

    let l_lnorm = launcher.launch(
        K::GaRmsNorm,
        &[(y_lat, &[d_lat, rows]), (w.latent_norm_w, &[d_lat]), (y_lat_norm, &[d_lat, rows])],
        &[cfg.norm_eps.to_bits()],
        space_1d(rows)?,
    )?;
    let n_lnorm = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_lnorm), after: vec![n_comb] });
    let n_up = match cfg.proj_precision {
        DensePrecision::Bf16 => {
            emit_bf16_nk_rows(rows, d_lat, d, [y_lat_norm, w.up_proj_w, u_routed], &[n_lnorm], nodes)?
        }
        DensePrecision::Fp8 => {
            let (u_fp8, u_sx, u_raw) = fp8_up.ok_or("FP8 mtp_inline missing up scratch")?;
            emit_fp8_linear_bf16(
                launcher,
                rows,
                d_lat,
                d,
                y_lat_norm,
                w.up_proj_w,
                w.up_proj_scale.ok_or("FP8 mtp_inline missing up_proj_scale")?,
                u_fp8,
                u_sx,
                u_raw,
                u_routed,
                &[n_lnorm],
                nodes,
            )?
        }
    };

    let l_sh_rn = launcher.launch(
        K::GaRmsNorm,
        &[(x_post_attn, &[d, rows]), (w.ffn_norm_w, &[d]), (h_shared, &[d, rows])],
        &[cfg.norm_eps.to_bits()],
        space_1d(rows)?,
    )?;
    let n_sh_rn = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_sh_rn), after: after_post_attn.to_vec() });

    let n_sh2 = match cfg.proj_precision {
        DensePrecision::Bf16 => {
            let mut sh1_deps = vec![n_sh_rn];
            if let Some(&last_mme) = w2_all_mme.last() {
                sh1_deps.push(last_mme);
            }
            let n_sh1 =
                emit_bf16_nk_rows(rows, d, d_sh, [h_shared, w.shared_w1, sh_h], &sh1_deps, nodes)?;
            let l_act = launcher.launch(
                K::NcRelu2,
                &[(sh_h, &[d_sh, rows]), (sh_a, &[d_sh, rows])],
                &[cfg.clamp_scale.to_bits()],
                space_2d(d_sh / 128, rows)?,
            )?;
            let n_act = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_act), after: n_sh1 });
            emit_bf16_nk_rows(rows, d_sh, d, [sh_a, w.shared_w2, u_shared], &[n_act], nodes)?
        }
        DensePrecision::Fp8 => {
            let (sh_fp8, sh_sx, sh_sa, sh_raw) =
                fp8_sh.ok_or("FP8 mtp_inline missing shared scratch")?;
            let extra_mme: Vec<usize> = w2_all_mme.last().copied().into_iter().collect();
            emit_shared_fp8_bf16(
                launcher,
                d,
                d_sh,
                cfg.clamp_scale,
                h_shared,
                w.shared_w1,
                w.shared_w1_scale.ok_or("FP8 mtp_inline missing shared_w1_scale")?,
                w.shared_w2,
                w.shared_w2_scale.ok_or("FP8 mtp_inline missing shared_w2_scale")?,
                sh_fp8,
                sh_sx,
                sh_h,
                sh_a,
                sh_sa,
                sh_raw,
                u_shared,
                rows,
                &[n_sh_rn],
                &extra_mme,
                nodes,
            )?
        }
    };

    let flat = d * rows;
    let mut s_deps = n_up;
    s_deps.extend(n_sh2);
    let l_sum = launcher.launch(
        K::Bf16Add,
        &[(u_routed, &[flat]), (u_shared, &[flat]), (u_sum, &[flat])],
        &[],
        space_1d(flat / 128)?,
    )?;
    let n_sum = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_sum), after: s_deps });
    let l_out = launcher.launch(
        K::Bf16Add,
        &[(x_post_attn, &[flat]), (u_sum, &[flat]), (x_out, &[flat])],
        &[],
        space_1d(flat / 128)?,
    )?;
    let n_out = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_out), after: vec![n_sum] });
    Ok(n_out)
}

fn v2_inline_layout(
    cfg: &MtpMoeConfig,
    rows: u32,
    sram_arena: Option<Span>,
    d_exp_live: u32,
) -> Result<(V2ScratchLayout, SpanSlice, Option<SpanSlice>, Option<SpanSlice>, u64), String> {
    if rows == 0 || rows > 16 {
        return Err(format!(
            "WideMtpSchedule::emit_v2_fp8_inline requires rows in 1..=16, got {rows}"
        ));
    }
    let dummy = mtp_as_moe_cfg(cfg);
    let (wants_sram, bank_budget) = match sram_arena {
        Some(sram) => (true, (sram.bytes() / 2).min(V2_SRAM_BANK_MAX_BYTES)),
        None => {
            // HBM fallback (no transient SRAM arena): cap to 1 expert per rotating HBM bank
            // (`2 * d_lat * d_exp_live <= 21 MiB` on Flash, `6 MiB` on Nano) so chained inline
            // drafts reuse Stage 3's scratch arena with zero extra HBM allocation.
            let one = u64::from(cfg.latent_dim)
                .checked_mul(u64::from(d_exp_live))
                .ok_or("WideMtpSchedule V2 bank budget overflow")?;
            (false, one)
        }
    };
    let sc = V2ScratchLayout::plan_with_budget(&dummy, rows, wants_sram, d_exp_live, bank_budget)?;
    if sc.plan.n_chunks() != 1 || sc.plan.use_3pass_plan {
        return Err(format!(
            "WideMtpSchedule::emit_v2_fp8_inline requires single-chunk V2 plan (rows={rows}, chunks={}, 3pass={})",
            sc.plan.n_chunks(),
            sc.plan.use_3pass_plan
        ));
    }
    let row_bf16 = u64::from(cfg.dim)
        .checked_mul(u64::from(rows))
        .and_then(|v| v.checked_mul(2))
        .ok_or("WideMtpSchedule V2 row scratch overflow")?
        .next_multiple_of(CACHE_LINE);
    let mut off = sc.total_bytes;
    let u_sum = SpanSlice { offset: off, bytes: row_bf16 };
    off = off
        .checked_add(row_bf16)
        .ok_or("WideMtpSchedule V2 u_sum scratch overflow")?;
    let (sh_h_bf16, sh_raw) = match cfg.proj_precision {
        DensePrecision::Bf16 => (None, None),
        DensePrecision::Fp8 => {
            let h = SpanSlice { offset: off, bytes: row_bf16 };
            off = off
                .checked_add(row_bf16)
                .ok_or("WideMtpSchedule V2 sh_h_bf16 scratch overflow")?;
            let r = SpanSlice { offset: off, bytes: row_bf16 };
            off = off
                .checked_add(row_bf16)
                .ok_or("WideMtpSchedule V2 sh_raw scratch overflow")?;
            (Some(h), Some(r))
        }
    };
    Ok((sc, u_sum, sh_h_bf16, sh_raw, off))
}

fn v2_inline_resolve_banks(
    sc: &V2ScratchLayout,
    sram_arena: Option<Span>,
    scratch: Span,
) -> Result<[Span; 2], String> {
    let bank_bytes = sc.plan.bank_bytes;
    if bank_bytes == 0 || !bank_bytes.is_multiple_of(256) {
        return Err(format!(
            "WideMtpSchedule V2 bank_bytes {bank_bytes} must be positive multiple of 256"
        ));
    }
    match sram_arena {
        Some(sram) => {
            let mut sram_map = ExpertSramMap::new(sram)?;
            let b0 = sram_map.reserve(
                ExpertSramUser::V2Bank0,
                SramPhase::ExpertMoe,
                0,
                bank_bytes,
            )?;
            let b1 = sram_map.reserve(
                ExpertSramUser::V2Bank1,
                SramPhase::ExpertMoe,
                bank_bytes,
                bank_bytes,
            )?;
            Ok([b0, b1])
        }
        None => {
            let slab = sc
                .hbm_banks_slab
                .ok_or("WideMtpSchedule V2 HBM fallback missing hbm_banks_slab")?
                .bind(scratch)?;
            let b0 = slab
                .subspan(0, bank_bytes)
                .map_err(|err| format!("mtp v2 hbm bank0: {err}"))?;
            let b1 = slab
                .subspan(bank_bytes, bank_bytes)
                .map_err(|err| format!("mtp v2 hbm bank1: {err}"))?;
            Ok([b0, b1])
        }
    }
}

impl WideMtpSchedule {
    /// Minimum HBM scratch bytes required for [`Self::emit_v2_fp8_inline`] at `rows` (`1..=16`).
    pub fn v2_inline_scratch_bytes(
        cfg: &MtpMoeConfig,
        rows: u32,
        sram_arena: Option<Span>,
        d_exp_live: u32,
    ) -> Result<u64, String> {
        let (_, _, _, _, total) = v2_inline_layout(cfg, rows, sram_arena, d_exp_live)?;
        Ok(total)
    }

    /// Resolves the two alternating FP8 weight bank spans (SRAM-B when `sram_arena.is_some()`, or
    /// disjoint HBM banks carved from `scratch`) reused across W1 and W2 waves in
    /// [`Self::emit_v2_fp8_inline`].
    pub fn v2_inline_bank_spans(
        cfg: &MtpMoeConfig,
        rows: u32,
        sram_arena: Option<Span>,
        scratch: Span,
        d_exp_live: u32,
    ) -> Result<[Span; 2], String> {
        let (sc, _, _, _, need) = v2_inline_layout(cfg, rows, sram_arena, d_exp_live)?;
        if scratch.bytes() < need {
            return Err(format!(
                "WideMtpSchedule::v2_inline_bank_spans scratch {} B < required {need} B",
                scratch.bytes()
            ));
        }
        v2_inline_resolve_banks(&sc, sram_arena, scratch)
    }

    /// Emits one complete `rows` (`1..=16`) single-stream MTP MoE layer using **V2 FP8-143
    /// living-row experts** (`V2RoutePlan` + `V2Split2Row` + `V2DeqFp8W1`/`V2DeqFp8W2` into
    /// rotating `<= 46 MiB` SRAM-B or HBM banks + `Fp32Gemm::fp8_143` + `V2Relu2Split` +
    /// `V2Comb2Row` with exact FP32 w2 overflow residuals) **inline** into the caller's `nodes`
    /// and `reuse` vectors so all 3 draft depths fuse into ONE single `PreparedDag` with zero
    /// `CompactTrain`, zero `Routes`, and zero extra HBM allocation outside `scratch`.
    // TODO(rusty-bends-overhaul): every scratch slice fits within `scratch`, alternating FP8
    // weight banks fit inside `sram_arena` (or disjoint HBM banks inside `scratch`) without
    // overlap, and every bank overwrite carries explicit WAR edges from all prior MME readers of
    // that bank (including across chained draft depths via `n_comb -> n_out -> next n_plan`).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_v2_fp8_inline(
        launcher: &dyn KernelLauncher,
        cfg: &MtpMoeConfig,
        w: &MtpMoeWeightSpans,
        v2: &V2Fp8WeightSpans,
        sram_arena: Option<Span>,
        scratch: Span,
        rows: u32,
        x_block_in: Span,
        x_post_attn: Span,
        x_out: Span,
        after_block_in: &[usize],
        after_post_attn: &[usize],
        nodes: &mut Vec<Node>,
        reuse: &mut Vec<Span>,
    ) -> Result<usize, String> {
        if x_post_attn.overlaps(x_out) {
            return Err(
                "WideMtpSchedule::emit_v2_fp8_inline requires disjoint x_post_attn and x_out".into(),
            );
        }
        let (sc, u_sum_sl, sh_h_bf16_sl, sh_raw_sl, need) =
            v2_inline_layout(cfg, rows, sram_arena, v2.d_exp_live)?;
        if scratch.bytes() < need {
            return Err(format!(
                "WideMtpSchedule::emit_v2_fp8_inline scratch {} B < required {need} B (T={rows})",
                scratch.bytes()
            ));
        }
        let banks = v2_inline_resolve_banks(&sc, sram_arena, scratch)?;
        for b in banks {
            if !reuse.iter().any(|s| s.address() == b.address() && s.bytes() == b.bytes()) {
                reuse.push(b);
            }
        }

        let (moe, weights) = (mtp_as_moe_cfg(cfg), mtp_as_moe_weights(w));
        let steps = V2Steps::new(launcher, &moe, &weights, sc, *v2, scratch);
        let vp = sc.plan;
        let bind = |sl: SpanSlice| sl.bind(scratch);
        let d = cfg.dim;
        let norm = |x: Span, w: Span, out: Span, after: &[usize], nodes: &mut Vec<Node>| {
            let views: [(Span, &[u32]); 3] = [(x, &[d, rows]), (w, &[d]), (out, &[d, rows])];
            let l = launcher.launch(K::GaRmsNorm, &views, &[cfg.norm_eps.to_bits()], space_1d(rows)?)?;
            Ok::<_, String>(push(nodes, l, after.to_vec()))
        };

        // 1. The input of the router and the experts, the choice of the experts, the slots.
        let (routed_src, norm_w, after) = if cfg.shortcut_moe {
            (x_block_in, w.shortcut_norm_w.ok_or("MTP shortcut_moe missing shortcut_norm_w")?, after_block_in)
        } else {
            (x_post_attn, w.ffn_norm_w, after_post_attn)
        };
        let h_shortcut = bind(sc.h_shortcut)?;
        let normed = norm(routed_src, norm_w, h_shortcut, after, nodes)?;
        let [router, mut down] = steps.router_and_down(h_shortcut, &[normed], nodes)?;
        let plan = steps.route(router, nodes)?;
        let placed = steps.place(plan, nodes)?;
        down.push(placed);
        let split = steps.split(down, nodes)?;

        // 2. The products of the experts and their sum.
        let mut readers = [Vec::new(), Vec::new()];
        let mut turns = BankTurns::new(banks, &mut readers, Some(placed));
        let products = steps.waves([0, vp.n_slots, 0, vp.n_waves], &mut turns, Some(split), nodes)?;
        let mut added = steps.routed_sum(&products, nodes)?;

        // 3. The shared expert, whose first product follows the last one of the experts.
        let last: Vec<usize> = products.last().copied().into_iter().collect();
        let (h_shared, u_shared) = (bind(sc.h_shared)?, bind(sc.u_shared)?);
        added.extend(match cfg.proj_precision {
            DensePrecision::Bf16 => {
                let mut after = vec![norm(x_post_attn, w.ffn_norm_w, h_shared, after_post_attn, nodes)?];
                after.extend(last);
                let first = steps.shared_first(x_post_attn, Some((h_shared, None, after)), Vec::new(), nodes)?;
                steps.shared_second(first, nodes)?
            }
            DensePrecision::Fp8 => {
                let missing = "FP8 drafter experts: a shared product without its scale or scratch";
                let part = |s: Option<SpanSlice>| bind(s.ok_or(missing)?);
                let h_bf16 = part(sh_h_bf16_sl)?;
                let normed = norm(x_post_attn, w.ffn_norm_w, h_bf16, after_post_attn, nodes)?;
                emit_shared_fp8_bf16(
                    launcher,
                    d,
                    cfg.shared_hidden_dim,
                    cfg.clamp_scale,
                    h_bf16,
                    w.shared_w1,
                    w.shared_w1_scale.ok_or(missing)?,
                    w.shared_w2,
                    w.shared_w2_scale.ok_or(missing)?,
                    h_shared,
                    part(sc.sh_sx)?,
                    bind(sc.sh_h)?,
                    bind(sc.sh_a)?,
                    part(sc.sh_sa)?,
                    part(sh_raw_sl)?,
                    u_shared,
                    rows,
                    &[normed],
                    &last,
                    nodes,
                )?
            }
        });

        // 4. `x_out = x_post_attn + (experts + shared expert)`.
        let flat = d.checked_mul(rows).ok_or("mtp v2 Bf16Add flat overflow")?;
        let add = |[a, b, out]: [Span; 3], after: Vec<usize>, nodes: &mut Vec<Node>| {
            let views: [(Span, &[u32]); 3] = [(a, &[flat]), (b, &[flat]), (out, &[flat])];
            let l = launcher.launch(K::Bf16Add, &views, &[], space_1d(flat / 128)?)?;
            Ok::<_, String>(push(nodes, l, after))
        };
        let u_sum = bind(u_sum_sl)?;
        let summed = add([bind(sc.u_routed)?, u_shared, u_sum], added, nodes)?;
        add([x_post_attn, u_sum, x_out], vec![summed], nodes)
    }
}
