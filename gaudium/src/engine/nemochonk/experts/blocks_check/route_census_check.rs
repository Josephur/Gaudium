//! Guarded one-card V2 FP8-143 route census and controlled replay runner
//! (`--nc-direct-check v2-route-census:<spec>`).
//!
//! Captures actual `ids`, `rw_in`, `rw_sorted`, `hist`, `row_map`, `slot_map`, `slot_meta`, and
//! (when compact) `route_words` at an already-drained end-of-block diagnostic boundary with zero
//! changes to normal serving DAGs or kernels. Validates every snapshot against structural
//! invariants and CPU reconstruction, summarizes `w2_ovf_idx` correction hits per 128-output
//! group, and optionally replays a saved route dump with forced `ids`/`rw_in` (skipping the
//! router) against the integrated reference output.

use super::common::*;
use super::*;
use crate::engine::nemochonk::experts::route_census::{
    hex_encode, load_and_validate_dump_file, parse_route_census_cli_spec,
    validate_v2_route_snapshot, write_dump_file, RouteCaptureMode, RouteCompactLayout,
    RouteDispatchMode, RouteSource, V2RouteMeta, V2RouteSnapshot, ROUTE_CENSUS_SCHEMA_VERSION,
};
use crate::engine::nemochonk::experts::weights::V2Matrices;
use crate::engine::nemochonk::experts::wide::V2_COMPACT_MIN_ROWS;
use crate::engine::w4::v2_w2_chunks_shift;
use crate::sha256::Sha256;
use std::fs::OpenOptions;
use std::io::Write as _;

fn sha256_u16_hex(words: &[u16]) -> String {
    let mut h = Sha256::new();
    for &w in words {
        h.update(&w.to_le_bytes());
    }
    hex_encode(&h.finalize())
}

fn first_u16_diff(a: &[u16], b: &[u16]) -> (usize, Option<usize>) {
    let mut diffs = 0usize;
    let mut first = None;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        if x != y {
            if first.is_none() {
                first = Some(i);
            }
            diffs += 1;
        }
    }
    let len_diff = a.len().abs_diff(b.len());
    if len_diff > 0 && first.is_none() {
        first = Some(a.len().min(b.len()));
    }
    (diffs + len_diff, first)
}

fn load_block_ref_rows(
    ref_dir: &Path,
    blk_idx: usize,
    d: u32,
    s: u32,
) -> Result<(Vec<Vec<u8>>, Vec<Vec<u8>>, bool), String> {
    let row_elems = (d as usize) * (s as usize);
    let mut pool_bi = Vec::new();
    let mut pool_mx = Vec::new();
    let pre_bi_path = ref_dir.join(format!("prefill_block_{:02}_streams_out.npy", blk_idx - 1));
    let pre_mx_path = ref_dir.join(format!("prefill_block_{blk_idx:02}_mixer_out.npy"));
    let has_prefill = pre_bi_path.is_file() && pre_mx_path.is_file();
    if has_prefill {
        let bi_all = read_npy_f32(&pre_bi_path)?;
        let mx_all = read_npy_f32(&pre_mx_path)?;
        let t_pre = bi_all.len() / row_elems;
        if t_pre == 0 || mx_all.len() / (d as usize) < t_pre {
            return Err(format!(
                "prefill ref for blk {blk_idx:02} has mismatched lengths (bi={}, mx={})",
                bi_all.len(),
                mx_all.len()
            ));
        }
        for r in 0..t_pre {
            pool_bi.push(f32_to_bf16_bytes(&bi_all[r * row_elems..(r + 1) * row_elems]));
            pool_mx.push(f32_to_bf16_bytes(&mx_all[r * (d as usize)..(r + 1) * (d as usize)]));
        }
        return Ok((pool_bi, pool_mx, true));
    }
    let dec_bi_path = ref_dir.join(format!("decode_00_block_{:02}_streams_out.npy", blk_idx - 1));
    let dec_mx_path = ref_dir.join(format!("decode_00_block_{blk_idx:02}_mixer_out.npy"));
    if dec_bi_path.is_file() && dec_mx_path.is_file() {
        let dec_bi = read_npy_f32(&dec_bi_path)?;
        let dec_mx = read_npy_f32(&dec_mx_path)?;
        pool_bi.push(f32_to_bf16_bytes(&dec_bi));
        pool_mx.push(f32_to_bf16_bytes(&dec_mx));
        return Ok((pool_bi, pool_mx, false));
    }
    Err(format!(
        "missing reference inputs for blk {blk_idx:02} under {} (need prefill_block_{:02}_streams_out.npy + prefill_block_{blk_idx:02}_mixer_out.npy or decode_00_block_*)",
        ref_dir.display(),
        blk_idx - 1
    ))
}

fn zero_span(
    session: &mut DagSession,
    buf: ResidentBuffer,
    bump: &Bump,
    span: Span,
) -> Result<(), String> {
    let chunk = 1 << 20;
    let zeros = vec![0u8; chunk];
    let base_off = bump.offset(span);
    let mut done = 0u64;
    while done < span.bytes() {
        let n = (span.bytes() - done).min(chunk as u64);
        direct_load::upload(session, buf, base_off + done, &zeros[..n as usize])
            .map_err(|e| format!("zero span at {done}: {e}"))?;
        done += n;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn download_v2_snapshot(
    session: &mut DagSession,
    buf: ResidentBuffer,
    bump: &Bump,
    routes: Option<&Routes>,
    sched: &WideMoeSchedule,
    meta: V2RouteMeta,
) -> Result<V2RouteSnapshot, String> {
    let (vp, sc, _) = sched
        .v2
        .ok_or("internal: download_v2_snapshot requires V2 schedule")?;
    let bind = |sl: SpanSlice| sl.bind(sched.scratch);
    let ids = bytes_to_i32s(&download(session, buf, bump, bind(sc.ids)?)?);
    let rw_in = Some(bytes_to_f32s(&download(session, buf, bump, bind(sc.rw_in)?)?));
    let rw_sorted = Some(bytes_to_f32s(&download(session, buf, bump, bind(sc.rw_sorted)?)?));
    let hist = if vp.use_3pass_plan {
        let h_slice = sc.hist.ok_or("internal: 3-pass V2 plan missing hist span")?;
        Some(bytes_to_i32s(&download(session, buf, bump, bind(h_slice)?)?))
    } else {
        None
    };
    let row_map = bytes_to_i32s(&download(session, buf, bump, bind(sc.row_map)?)?);
    let slot_map = bytes_to_i32s(&download(session, buf, bump, bind(sc.slot_map)?)?);
    let slot_meta = bytes_to_i32s(&download(session, buf, bump, bind(sc.slot_meta)?)?);
    let route_words = match (sched.v2_compact_route_info(), routes) {
        (Some((src_span, total_words, _, _, _)), Some(r)) => {
            let rbuf = r
                .buffer()
                .ok_or("internal: compact route download missing backing buffer")?;
            let rstorage = r.storage().map_err(|e| format!("routes.storage: {e}"))?;
            let off = src_span
                .address()
                .checked_sub(rstorage.address())
                .ok_or("compact route span precedes route arena")?;
            let bytes = u64::from(total_words) * 4;
            let raw = session
                .download_range(rbuf, off, bytes)
                .map_err(|e| format!("download compact route_words: {e}"))?;
            Some(
                raw.chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )
        }
        (Some(_), None) => {
            return Err("internal: compact schedule present without Routes handle".into());
        }
        (None, _) => None,
    };
    Ok(V2RouteSnapshot {
        meta,
        ids,
        rw_in,
        rw_sorted,
        hist,
        row_map,
        slot_map,
        slot_meta,
        route_words,
    })
}

/// Runs a controlled forced-route replay for BF16 latent/shared V2 static blocks:
/// uploads saved `ids` and `rw_in`, skips the router GEMM and `NcRoute`, runs the exact
/// V2 planner + `V2Split2Row` + rotating SRAM-B chunk waves + `V2Comb2Row` + `up_proj` +
/// shared expert + `NcWresWrite2`, and drains after execution.
#[allow(clippy::too_many_arguments)]
fn run_forced_v2_replay(
    session: &mut DagSession,
    kernels: &TableKernels<'_>,
    buf: ResidentBuffer,
    bump: &Bump,
    cfg: &MoeBlockConfig,
    mw: &crate::engine::nemochonk::experts::weights::MoeWeightSpans,
    v2_sp: crate::engine::nemochonk::experts::weights::V2Fp8WeightSpans,
    sched: &WideMoeSchedule,
    sram_arena: Span,
    s_bi: Span,
    s_pm: Span,
    s_out: Span,
    forced_ids: &[i32],
    forced_rw_in: &[f32],
) -> Result<(Vec<u16>, f64), String> {
    use crate::engine::nemochonk::experts::direct_kernels::space_interleaved_24;
    use g2cf_mme_desc::{Fp32Gemm, Fp32Matrix, Fp8Matrix};

    if cfg.latent_precision != DensePrecision::Bf16 || cfg.shared_precision != DensePrecision::Bf16 {
        return Err(
            "forced V2 replay currently requires BF16 latent and shared precision (Flash hybrid)".into(),
        );
    }
    let V2Matrices::Packed {
        w1_codes_lo,
        w1_codes_hi,
        w1_dshifts,
        w2_codes_lo,
        w2_codes_hi,
        w2_dshifts,
        w2_blk_meta,
    } = v2_sp.matrices
    else {
        return Err("forced V2 replay currently supports packed V2 matrices only".into());
    };
    let (vp, sc, _) = sched.v2.ok_or("forced V2 replay requires V2 schedule")?;
    let bind = |sl: SpanSlice| sl.bind(sched.scratch);

    zero_span(session, buf, bump, bind(sc.row_map)?)?;
    zero_span(session, buf, bump, bind(sc.slot_map)?)?;
    zero_span(session, buf, bump, bind(sc.slot_meta)?)?;
    zero_span(session, buf, bump, bind(sc.rw_sorted)?)?;
    if let Some(h) = sc.hist {
        zero_span(session, buf, bump, bind(h)?)?;
    }
    zero_span(session, buf, bump, s_out)?;
    upload(session, buf, bump, bind(sc.ids)?, &i32s_to_bytes(forced_ids))?;
    upload(session, buf, bump, bind(sc.rw_in)?, &f32s_to_bytes(forced_rw_in))?;

    let d = cfg.dim;
    let s = cfg.num_streams;
    let e_cnt = cfg.num_experts;
    let kr = cfg.top_k;
    let d_lat = cfg.latent_dim;
    let d_el = vp.d_exp_live;
    let d_sh = cfg.shared_hidden_dim;
    let rows = vp.rows;
    let nblk1 = d_lat / 32;
    let nblk2 = cfg.expert_hidden_dim / 32;
    let tiles1 = d_el / 256;
    let tiles2 = d_lat / 256;
    let ch_shift = v2_w2_chunks_shift(cfg.expert_hidden_dim);
    let n_w2_chunks = 1u32 << ch_shift;
    let sram_b0 = sram_arena.subspan(0, vp.bank_bytes).map_err(|e| e.to_string())?;
    let sram_b1 = sram_arena
        .subspan(vp.bank_bytes, vp.bank_bytes)
        .map_err(|e| e.to_string())?;
    let bank_lines = (vp.bank_bytes / 256) as u32;
    let m_tot = vp.m_total();
    let hidden_slot = u64::from(2 * vp.slot_rows) * u64::from(d_el) * 4;
    let out_slot = u64::from(2 * vp.slot_rows) * u64::from(d_lat) * 4;
    let a1_slot = u64::from(2 * vp.slot_rows) * u64::from(d_lat);
    let a2_slot = u64::from(2 * vp.slot_rows) * u64::from(d_el);

    let emit_post = |nodes: &mut Vec<Node>, l: &SessionLauncher<'_, '_>, after: &[usize]| -> Result<(), String> {
        let s_y = bind(sc.s_y)?;
        let s_a2 = bind(sc.s_a2)?;
        let y_lat = bind(sc.y_lat)?;
        let y_lat_norm = bind(sc.y_lat_norm)?;
        let lc = l.launch(
            K::V2Comb2Row,
            &[
                (s_y, &[64, (s_y.bytes() / 256) as u32]),
                (v2_sp.w2_r2_scale, &[d_lat, e_cnt]),
                (bind(sc.s_a)?, &[64, m_tot]),
                (bind(sc.slot_map)?, &[4, kr, rows]),
                (bind(sc.rw_sorted)?, &[kr, rows]),
                (s_a2, &[256, (s_a2.bytes() / 256) as u32]),
                (v2_sp.w2_ovf_idx, &[2, d_lat / 128, e_cnt]),
                (v2_sp.w2_ovf_meta, &[4, v2_sp.w2_ovf_entries]),
                (v2_sp.w2_ovf_w, &[64, v2_sp.w2_ovf_entries]),
                (y_lat, &[d_lat, rows]),
            ],
            &[u32::from(v2_sp.has_ovf) | ((d_el / 256) << 1)],
            space_3d_balanced(d_lat / 128, rows, 1)?,
        )?;
        let nc = nodes.len();
        nodes.push(Node { op: Operation::Tpc(lc), after: after.to_vec() });
        let ln = l.launch(
            K::GaRmsNorm,
            &[(y_lat, &[d_lat, rows]), (mw.latent_norm_w, &[d_lat]), (y_lat_norm, &[d_lat, rows])],
            &[cfg.norm_eps.to_bits()],
            space_1d(rows)?,
        )?;
        let nn = nodes.len();
        nodes.push(Node { op: Operation::Tpc(ln), after: vec![nc] });
        let mut written =
            emit_bf16_nk_rows(rows, d_lat, d, [y_lat_norm, mw.up_proj_w, bind(sc.u_routed)?], &[nn], nodes)?;
        let l_rn = l.launch(
            K::NcWresReadNorm,
            &[
                (s_pm, &[d, s, rows]),
                (mw.ffn_read_logit, &[s]),
                (mw.ffn_norm_w, &[d]),
                (bind(sc.h_shared)?, &[d, rows]),
            ],
            &[cfg.norm_eps.to_bits()],
            space_1d(rows)?,
        )?;
        let n_rn = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_rn), after: vec![] });
        let n1 = emit_bf16_nk_rows(rows, d, d_sh, [bind(sc.h_shared)?, mw.shared_w1, bind(sc.sh_h)?], &[n_rn], nodes)?;
        let l_act = l.launch(
            K::NcRelu2,
            &[(bind(sc.sh_h)?, &[d_sh, rows]), (bind(sc.sh_a)?, &[d_sh, rows])],
            &[cfg.clamp_scale.to_bits()],
            space_2d(d_sh / 128, rows)?,
        )?;
        let n_act = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_act), after: n1 });
        written.extend(emit_bf16_nk_rows(
            rows,
            d_sh,
            d,
            [bind(sc.sh_a)?, mw.shared_w2, bind(sc.u_shared)?],
            &[n_act],
            nodes,
        )?);
        let l_wr = l.launch(
            K::NcWresWrite2,
            &[
                (s_pm, &[d, s, rows]),
                (bind(sc.u_routed)?, &[d, rows]),
                (bind(sc.u_shared)?, &[d, rows]),
                (mw.ffn_write_logit, &[s]),
                (mw.ffn_retention_logit, &[s]),
                (s_out, &[d, s, rows]),
            ],
            &[cfg.max_forget.to_bits()],
            space_2d(d / 128, rows)?,
        )?;
        nodes.push(Node { op: Operation::Tpc(l_wr), after: written });
        Ok(())
    };

    let emit_chunk = |nodes: &mut Vec<Node>,
                      l: &SessionLauncher<'_, '_>,
                      s0: u32,
                      s_cnt: u32,
                      w0: u32,
                      w_cnt: u32,
                      with_pre: bool,
                      with_post: bool|
     -> Result<(), String> {
        let mut planned = None;
        let mut split_idx = None;
        if with_pre {
            let h_sc = bind(sc.h_shortcut)?;
            let l_rn = l.launch(
                K::NcWresReadNorm,
                &[
                    (s_bi, &[d, s, rows]),
                    (mw.shortcut_read_logit, &[s]),
                    (mw.shortcut_norm_w, &[d]),
                    (h_sc, &[d, rows]),
                ],
                &[cfg.norm_eps.to_bits()],
                space_1d(rows)?,
            )?;
            let n_rn = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_rn), after: vec![] });
            let mut down = emit_bf16_nk_rows(
                rows,
                d,
                d_lat,
                [h_sc, mw.down_proj_w, bind(sc.z_lat)?],
                &[n_rn],
                nodes,
            )?;
            let pack_hd = vp.h_shift | (d_lat << 16);
            let plan_node = if vp.use_3pass_plan {
                let g = 24u32.min(rows);
                let t_per_g = rows.div_ceil(g);
                let s_per_g = vp.n_slots.div_ceil(g);
                let hist = bind(sc.hist.ok_or("missing hist")?)?;
                let before = bind(sc.before.ok_or("missing before")?)?;
                let l0 = l.launch(
                    K::V2PlanCount,
                    &[
                        (bind(sc.ids)?, &[kr, rows]),
                        (bind(sc.rw_in)?, &[kr, rows]),
                        (hist, &[e_cnt, g]),
                        (bind(sc.rw_sorted)?, &[kr, rows]),
                    ],
                    &[t_per_g],
                    space_1d(g)?,
                )?;
                let n0 = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l0), after: vec![] });
                let l1 = l.launch(
                    K::NcWaveSum,
                    &[(hist, &[e_cnt, g]), (before, &[e_cnt, g + 1])],
                    &[],
                    space_1d(1)?,
                )?;
                let n1 = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l1), after: vec![n0] });
                let l2 = l.launch(
                    K::V2PlanPlace,
                    &[
                        (bind(sc.ids)?, &[kr, rows]),
                        (v2_sp.exp_meta, &[4, e_cnt]),
                        (before, &[e_cnt, g + 1]),
                        (bind(sc.row_map)?, &[m_tot]),
                        (bind(sc.slot_map)?, &[4, kr, rows]),
                        (bind(sc.slot_meta)?, &[4, vp.n_slots]),
                    ],
                    &[pack_hd, vp.n_slots, t_per_g | (s_per_g << 16)],
                    space_1d(g)?,
                )?;
                let n2 = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l2), after: vec![n1] });
                n2
            } else {
                let lp = l.launch(
                    K::V2RoutePlan,
                    &[
                        (bind(sc.ids)?, &[kr, rows]),
                        (bind(sc.rw_in)?, &[kr, rows]),
                        (v2_sp.exp_meta, &[4, e_cnt]),
                        (bind(sc.row_map)?, &[m_tot]),
                        (bind(sc.slot_map)?, &[4, kr, rows]),
                        (bind(sc.rw_sorted)?, &[kr, rows]),
                        (bind(sc.slot_meta)?, &[4, vp.n_slots]),
                    ],
                    &[pack_hd, vp.n_slots],
                    space_1d(1)?,
                )?;
                let np = nodes.len();
                nodes.push(Node { op: Operation::Tpc(lp), after: vec![] });
                np
            };
            down.push(plan_node);
            let (g_sp, sp) = space_interleaved_24(m_tot)?;
            let ls = l.launch(
                K::V2Split2Row,
                &[
                    (bind(sc.z_lat)?, &[d_lat, rows]),
                    (bind(sc.row_map)?, &[m_tot]),
                    (bind(sc.slot_meta)?, &[4, vp.n_slots]),
                    (bind(sc.a1_fp8)?, &[d_lat, 2 * m_tot]),
                    (bind(sc.s_x)?, &[64, m_tot]),
                ],
                &[vp.h_shift | (g_sp << 8)],
                sp,
            )?;
            let ns = nodes.len();
            nodes.push(Node { op: Operation::Tpc(ls), after: down });
            planned = Some(plan_node);
            split_idx = Some(ns);
        }

        let hidden = bind(sc.s_h)?
            .subspan(0, u64::from(s_cnt) * hidden_slot)
            .map_err(|e| e.to_string())?;
        let mut readers: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let mut used = [false; 2];
        let mut turn = 0usize;
        let mut tail_w1: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for dw in 0..w_cnt {
            let first = (w0 + dw) * vp.w_exp;
            let at = turn & 1;
            turn += 1;
            let bank = if at == 0 { sram_b0 } else { sram_b1 };
            let mut after = std::mem::take(&mut readers[at]);
            if !std::mem::replace(&mut used[at], true) {
                if let Some(p) = planned.filter(|p| !after.contains(p)) {
                    after.push(p);
                }
            }
            let ld = l.launch(
                K::V2DeqFp8W1,
                &[
                    (w1_codes_lo, &[256, d_lat / 2, v2_sp.w1_tiles_lo]),
                    (w1_codes_hi, &[256, d_lat / 2, v2_sp.w1_tiles_hi]),
                    (w1_dshifts, &[256, nblk1, v2_sp.w1_total_tiles]),
                    (bind(sc.slot_meta)?, &[4, vp.n_slots]),
                    (bank, &[256, bank_lines]),
                ],
                &[first, tiles1],
                space_3d_balanced(tiles1, vp.w_exp, nblk1)?,
            )?;
            let nd = nodes.len();
            nodes.push(Node { op: Operation::Tpc(ld), after });
            let mut mme_after = vec![nd];
            mme_after.extend(split_idx);
            let mut prods = Vec::new();
            let a1_all = bind(sc.a1_fp8)?;
            for i in 0..vp.w_exp {
                let a = a1_all
                    .subspan(u64::from(first + i) * a1_slot, a1_slot)
                    .map_err(|e| e.to_string())?;
                let b = bank
                    .subspan(u64::from(i) * vp.slot_bank_bytes, vp.slot_bank_bytes)
                    .map_err(|e| e.to_string())?;
                let c = hidden
                    .subspan(u64::from(dw * vp.w_exp + i) * hidden_slot, hidden_slot)
                    .map_err(|e| e.to_string())?;
                let g = Fp32Gemm::fp8_143(
                    2 * vp.slot_rows,
                    d_lat,
                    d_el,
                    BLayout::Kn,
                    Fp8Matrix::new(a.address(), a.bytes(), d_lat, 7),
                    Fp8Matrix::new(b.address(), b.bytes(), d_el, 7),
                    Fp32Matrix::new(c.address(), c.bytes(), d_el),
                )
                .map_err(|e| format!("forced w1 Fp32Gemm: {e:?}"))?;
                let g = direct_dense::preserve_qualified_short_rows(g);
                prods.push(nodes.len());
                nodes.push(Node { op: Operation::Fp32(g), after: mme_after.clone() });
            }
            readers[at].clone_from(&prods);
            tail_w1[(dw & 1) as usize] = prods;
        }

        let act_rows = s_cnt * vp.slot_rows;
        let line_slice = |sl: SpanSlice| {
            bind(sl)?.subspan(u64::from(s0 * vp.slot_rows) * 256, u64::from(act_rows) * 256)
                .map_err(|e| e.to_string())
        };
        let a2_span = bind(sc.s_a2)?
            .subspan(u64::from(s0) * a2_slot, u64::from(s_cnt) * a2_slot)
            .map_err(|e| e.to_string())?;
        let (ga, sp_a) = space_interleaved_24(act_rows)?;
        let la = l.launch(
            K::V2Relu2Split,
            &[
                (hidden, &[64, (hidden.bytes() / 256) as u32]),
                (v2_sp.w1_r1_scale, &[256, v2_sp.w1_total_tiles]),
                (line_slice(sc.s_x)?, &[64, act_rows]),
                (bind(sc.slot_meta)?, &[4, vp.n_slots]),
                (a2_span, &[256, (a2_span.bytes() / 256) as u32]),
                (line_slice(sc.s_a)?, &[64, act_rows]),
            ],
            &[cfg.clamp_scale.to_bits(), s0, vp.h_shift | (ga << 8) | (d_el << 16)],
            sp_a,
        )?;
        let na = nodes.len();
        nodes.push(Node { op: Operation::Tpc(la), after: tail_w1.concat() });

        let mut tail_w2: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let bm_dim0 = nblk2 / 4 + n_w2_chunks;
        for dw in 0..w_cnt {
            let first = (w0 + dw) * vp.w_exp;
            let at = turn & 1;
            turn += 1;
            let bank = if at == 0 { sram_b0 } else { sram_b1 };
            let after = std::mem::take(&mut readers[at]);
            let ld = l.launch(
                K::V2DeqFp8W2,
                &[
                    (w2_codes_lo, &[256, v2_sp.w2_pairs_lo, tiles2]),
                    (w2_codes_hi, &[256, v2_sp.w2_pairs_hi, tiles2]),
                    (w2_dshifts, &[256, nblk2, tiles2, e_cnt]),
                    (w2_blk_meta, &[bm_dim0, e_cnt]),
                    (bind(sc.slot_meta)?, &[4, vp.n_slots]),
                    (bank, &[256, bank_lines]),
                ],
                &[first, d_el | (ch_shift << 16)],
                space_3d_balanced(tiles2, vp.w_exp, n_w2_chunks)?,
            )?;
            let nd = nodes.len();
            nodes.push(Node { op: Operation::Tpc(ld), after });
            let mut prods = Vec::new();
            let a2_all = bind(sc.s_a2)?;
            let sy_all = bind(sc.s_y)?;
            for i in 0..vp.w_exp {
                let a = a2_all
                    .subspan(u64::from(first + i) * a2_slot, a2_slot)
                    .map_err(|e| e.to_string())?;
                let b = bank
                    .subspan(u64::from(i) * vp.slot_bank_bytes, vp.slot_bank_bytes)
                    .map_err(|e| e.to_string())?;
                let c = sy_all
                    .subspan(u64::from(first + i) * out_slot, out_slot)
                    .map_err(|e| e.to_string())?;
                let g = Fp32Gemm::fp8_143(
                    2 * vp.slot_rows,
                    d_el,
                    d_lat,
                    BLayout::Kn,
                    Fp8Matrix::new(a.address(), a.bytes(), d_el, 7),
                    Fp8Matrix::new(b.address(), b.bytes(), d_lat, 7),
                    Fp32Matrix::new(c.address(), c.bytes(), d_lat),
                )
                .map_err(|e| format!("forced w2 Fp32Gemm: {e:?}"))?;
                let g = direct_dense::preserve_qualified_short_rows(g);
                prods.push(nodes.len());
                nodes.push(Node { op: Operation::Fp32(g), after: vec![nd, na] });
            }
            readers[at].clone_from(&prods);
            tail_w2[(dw & 1) as usize] = prods;
        }
        if with_post {
            emit_post(nodes, l, &tail_w2.concat())?;
        }
        Ok(())
    };

    let n_chunks = vp.n_chunks();
    let mut dags = Vec::with_capacity(n_chunks as usize + usize::from(n_chunks > 1));
    let reuse = [sram_b0, sram_b1];
    for ch in 0..n_chunks {
        let s0 = ch * vp.c_slots;
        let s_cnt = vp.c_slots.min(vp.n_slots - s0);
        let w0 = s0 / vp.w_exp;
        let w_cnt = s_cnt / vp.w_exp;
        let dag = session
            .prepare_tiled_windows_reusing(&reuse, |b| {
                let l = SessionLauncher { binder: b, kernels };
                let mut nodes = Vec::new();
                emit_chunk(&mut nodes, &l, s0, s_cnt, w0, w_cnt, ch == 0, n_chunks == 1)
                    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                b.with_tiled_reuse(nodes, &reuse)
                    .map_err(|e| -> Box<dyn std::error::Error> { format!("forced chunk reuse: {e:?}").into() })
            })
            .map_err(|e| format!("prepare forced chunk {ch}: {e}"))?;
        dags.push(dag);
    }
    if n_chunks > 1 {
        let dag = session
            .prepare_tiled_windows_reusing(&[], |b| {
                let l = SessionLauncher { binder: b, kernels };
                let mut nodes = Vec::new();
                emit_post(&mut nodes, &l, &[])
                    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                b.with_tiled_reuse(nodes, &[])
                    .map_err(|e| -> Box<dyn std::error::Error> { format!("forced post reuse: {e:?}").into() })
            })
            .map_err(|e| format!("prepare forced post: {e}"))?;
        dags.push(dag);
    }

    let run_res = (|| -> Result<(Vec<u16>, f64), String> {
        let refs: Vec<&PreparedDag> = dags.iter().collect();
        session
            .run_sequence_streamed(&refs)
            .map_err(|e| format!("forced replay run: {e}"))?;
        let got = bytes_to_u16s(&download(session, buf, bump, s_out)?);
        let (sh, lg) = if rows <= 8 { (4, 20) } else { (1, 3) };
        let us = time_streamed_seq_delta_us(session, &refs, sh, lg)?;
        Ok((got, us))
    })();
    let mut rel_err = Ok(());
    for d_sub in dags {
        if let Err(e) = session.release(d_sub) {
            rel_err = Err(format!("release forced dag: {e}"));
        }
    }
    let out = run_res?;
    rel_err?;
    Ok(out)
}

/// Entrypoint for `--nc-direct-check v2-route-census:<spec> <kernels_dir> <model_dir> <h6_path>`.
pub fn run_v2_route_census(
    kernels_dir: &Path,
    model_dir: &Path,
    args_spec: &str,
    h6_path: &Path,
) -> Result<(), String> {
    let cli = parse_route_census_cli_spec(args_spec)?;
    let flash_dir = cli.flash_dir.as_deref().unwrap_or(model_dir);
    let ref_dir = cli.ref_dir.as_deref().ok_or(
        "v2-route-census requires ref=<ref_dir> containing prefill_block_XX_{streams_out,mixer_out}.npy (or decode_00_block_*)",
    )?;
    if let Some(out) = &cli.out_dir {
        fs::create_dir_all(out)
            .map_err(|e| format!("create out dir {}: {e}", out.display()))?;
    }

    let replay_dump = match &cli.replay_path {
        Some(path) => {
            let (snap, census) = load_and_validate_dump_file(path)?;
            if snap.rw_in.is_none() {
                return Err(format!(
                    "replay dump {} is missing rw_in_bits (required to force routing without the router)",
                    path.display()
                ));
            }
            Some((snap, census))
        }
        None => None,
    };

    let _grant = direct_owner::acquire(None)?;
    let live_rep = LiveReporter::for_active_device(flash_dir);
    live_rep.set_phase("loading", "nc-direct-check v2-route-census");

    let h6_bytes = direct_load::load_h6(h6_path).map_err(|e| e.to_string())?;
    let texts = TableTexts::load(&DEFS, kernels_dir).map_err(|e| e.to_string())?;

    let buffer_bytes: u64 = 10_240 << 20;
    let arena_bytes: u64 = buffer_bytes + (400 << 20);
    let config = direct_owner::routed_config(arena_bytes, 0)?;
    let raw_session = if g2cf_exec::runtime::dag_sram_b_preflight().is_ok() {
        DagSession::open_compact_mme_sram_b(config)
            .map_err(|e| format!("open compact sram-b session: {e}"))?
    } else {
        DagSession::open_compact_mme_reports(config)
            .map_err(|e| format!("open compact reports session: {e}"))?
    };
    let mut session = routes::opened(raw_session).map_err(|e| format!("routes::opened: {e}"))?;

    let res = (|| -> Result<(), String> {
        session
            .set_mme_report_limit(MME_REPORT_LIMIT)
            .map_err(|e| format!("{e}"))?;
        session
            .set_mme_completion_reports(true)
            .map_err(|e| format!("{e}"))?;
        session
            .install_h6(
                &Coefficients::verify(H6_VERSION, &h6_bytes).map_err(|e| format!("{e}"))?,
            )
            .map_err(|e| format!("{e}"))?;
        let kernels = texts.stage(&mut session).map_err(|e| e.to_string())?;
        let buf = session
            .alloc_hbm_aligned(buffer_bytes, 4096)
            .map_err(|e| format!("alloc HBM: {e}"))?;
        let sram_buf = session
            .alloc_sram_aligned(46 << 20, 4096)
            .map_err(|e| format!("alloc SRAM: {e}"))?;
        let sram_arena = sram_buf.span();
        let pair_caps = crate::engine::nemochonk::experts::wide::session_mme_pair_caps(&session);
        let mut routes_opt = if cli.dispatch == RouteDispatchMode::Compact {
            Some(Routes::open(&mut session).map_err(|e| format!("Routes::open: {e}"))?)
        } else {
            None
        };

        let spec = NemoChonkSpec::from_dir(flash_dir).map_err(|e| format!("spec: {e}"))?;
        let store = SafetensorsStore::open(flash_dir).map_err(|e| format!("store: {e}"))?;
        let max_t = *cli.rows.iter().max().unwrap_or(&1024);

        println!(
            "[v2-route-census] schema={} dispatch={} slot_h={} mode={} mme_caps=[0x{:x},0x{:x}] blocks={:?} rows={:?}",
            ROUTE_CENSUS_SCHEMA_VERSION,
            cli.dispatch.as_str(),
            cli.slot_h,
            cli.mode.as_str(),
            pair_caps[0],
            pair_caps[1],
            cli.blocks,
            cli.rows,
        );

        let mut census_file = match &cli.out_dir {
            Some(dir) => Some(
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(dir.join("census.jsonl"))
                    .map_err(|e| format!("open census.jsonl: {e}"))?,
            ),
            None => None,
        };

        for &blk_idx in &cli.blocks {
            live_rep.set_phase("census", &format!("blk {blk_idx:02}"));
            let blk = spec
                .blocks
                .get(blk_idx)
                .ok_or_else(|| format!("block index {blk_idx} out of range"))?;
            let cfg = MoeBlockConfig::from_block(&spec, blk)?;
            let base_plan = MoeWeightsPlan::from_block(&spec, blk)?;
            let scan = scan_moe_live_weights(&base_plan, blk, &store)?;
            let v2_plan = V2Fp8WeightsPlan::from_scan(&base_plan, &scan)?;
            let mut bump = Bump::new(buf);
            let s_mw = bump.alloc(v2_plan.total_bytes)?;
            let up = upload_moe_block_weights_v2(
                &mut session,
                buf,
                bump.offset(s_mw),
                &v2_plan,
                &scan,
                blk,
                &store,
            )?;
            let (mw, v2_sp) = v2_plan.bind(s_mw)?;
            let ovf_idx = bytes_to_i32s(&download(&mut session, buf, &bump, v2_sp.w2_ovf_idx)?);

            let (pool_bi, pool_mx, has_prefill) =
                load_block_ref_rows(ref_dir, blk_idx, cfg.dim, cfg.num_streams)?;
            let row_elems = (cfg.dim as usize) * (cfg.num_streams as usize);
            let row_bytes = row_elems * 2;

            let s_bi_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let s_mx_all = bump.alloc(u64::from(max_t) * u64::from(cfg.dim) * 2)?;
            let s_pm_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let s_out_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let sc_max = WideMoeScratchLayout::max_bytes_for_v2(
                &cfg,
                max_t,
                false,
                v2_sp.d_exp_live,
            )?;
            let s_sc = bump.alloc(sc_max)?;

            let mixer_wr = &blk.residual.writes[0];
            let s_mwl = bump.alloc(u64::from(cfg.num_streams) * 4)?;
            let s_mrl = bump.alloc(u64::from(cfg.num_streams) * 4)?;
            upload_spec_f32_vec(&mut session, buf, &bump, s_mwl, &store, &mixer_wr.write_logit)?;
            upload_spec_f32_vec(&mut session, buf, &bump, s_mrl, &store, &mixer_wr.retention_logit)?;

            println!(
                "[v2-route-census] blk={blk_idx:02} ckpt_layer={:?} d_exp={}->{} ovf_blks={} ovf_entries={} ref_rows={} has_prefill={has_prefill}",
                blk.ffn_ckpt_layer,
                cfg.expert_hidden_dim,
                v2_sp.d_exp_live,
                up.w2_ovf_blks,
                up.w2_ovf_entries,
                pool_bi.len(),
            );

            for &t in &cli.rows {
                let input_source = if !has_prefill {
                    "decode_row_repeated"
                } else if (t as usize) <= pool_bi.len() {
                    "ref_exact"
                } else {
                    "ref_tiled_unrotated"
                };
                let mut bi_buf = Vec::with_capacity((t as usize) * row_bytes);
                let mut mx_buf = Vec::with_capacity((t as usize) * (cfg.dim as usize) * 2);
                for r in 0..(t as usize) {
                    let sr = r % pool_bi.len();
                    bi_buf.extend_from_slice(&pool_bi[sr]);
                    mx_buf.extend_from_slice(&pool_mx[sr]);
                }
                let s_bi = s_bi_all.subspan(0, bi_buf.len() as u64).map_err(|e| e.to_string())?;
                let s_mx = s_mx_all.subspan(0, mx_buf.len() as u64).map_err(|e| e.to_string())?;
                let s_pm = s_pm_all.subspan(0, bi_buf.len() as u64).map_err(|e| e.to_string())?;
                let s_out = s_out_all.subspan(0, bi_buf.len() as u64).map_err(|e| e.to_string())?;
                upload(&mut session, buf, &bump, s_bi, &bi_buf)?;
                upload(&mut session, buf, &bump, s_mx, &mx_buf)?;
                run_one_dag(&mut session, |b| {
                    let l = SessionLauncher { binder: b, kernels: &kernels };
                    let mut nodes = Vec::new();
                    let _ = emit_wres_write(
                        &l,
                        cfg.dim,
                        cfg.num_streams,
                        t,
                        cfg.max_forget,
                        s_bi,
                        s_mx,
                        s_mwl,
                        s_mrl,
                        s_pm,
                        &[],
                        &mut nodes,
                    )?;
                    Ok(nodes)
                })?;

                let opts = WideMoeOptions {
                    storage: BankStorage::SramBDoubleBuffer { sram_arena },
                    scales_normal: [true, true],
                };
                let sched = if t <= 8 {
                    WideMoeSchedule::for_writing(
                        &cfg,
                        s_sc,
                        routes_opt.as_mut(),
                        t,
                        opts,
                        WideMoeBackend::V2Fp8(v2_sp),
                    )?
                } else {
                    WideMoeSchedule::for_reading_with_caps_and_slot_h(
                        &cfg,
                        s_sc,
                        routes_opt.as_mut(),
                        pair_caps,
                        t,
                        opts,
                        WideMoeBackend::V2Fp8(v2_sp),
                        cli.slot_h,
                    )?
                };
                let (vp, sc, _) = sched.v2.unwrap();
                let wants_compact_here =
                    cli.dispatch == RouteDispatchMode::Compact && t >= V2_COMPACT_MIN_ROWS;
                if wants_compact_here && !sched.has_v2_compact() {
                    return Err(format!(
                        "blk {blk_idx:02} T={t} slot_h={}: compact dispatch requested but schedule fell back to static (caps=[0x{:x},0x{:x}])",
                        cli.slot_h, pair_caps[0], pair_caps[1]
                    ));
                }

                // Clear routing and output buffers before launching so stale bytes cannot pass.
                let bind = |sl: SpanSlice| sl.bind(sched.scratch);
                zero_span(&mut session, buf, &bump, bind(sc.row_map)?)?;
                zero_span(&mut session, buf, &bump, bind(sc.slot_map)?)?;
                zero_span(&mut session, buf, &bump, bind(sc.slot_meta)?)?;
                zero_span(&mut session, buf, &bump, bind(sc.rw_sorted)?)?;
                if let Some(h) = sc.hist {
                    zero_span(&mut session, buf, &bump, bind(h)?)?;
                }
                zero_span(&mut session, buf, &bump, s_out)?;

                let mut dags = Vec::with_capacity(sched.program_count());
                for pi in 0..sched.program_count() {
                    dags.push(sched.prepare_program(
                        &mut session, &kernels, pi, &cfg, &mw, s_bi, s_pm, s_out,
                    )?);
                }
                let run_res = (|| -> Result<(Vec<u16>, f64), String> {
                    let refs: Vec<&PreparedDag> = dags.iter().collect();
                    session
                        .run_sequence_streamed(&refs)
                        .map_err(|e| format!("blk {blk_idx:02} T={t} run: {e}"))?;
                    let out = bytes_to_u16s(&download(&mut session, buf, &bump, s_out)?);
                    let (sh, lg) = if t <= 8 { (4, 20) } else { (1, 3) };
                    let us = time_streamed_seq_delta_us(&mut session, &refs, sh, lg)?;
                    Ok((out, us))
                })();
                let mut rel_err = Ok(());
                for d_sub in dags {
                    if let Err(e) = session.release(d_sub) {
                        rel_err = Err(format!("release dag: {e}"));
                    }
                }
                let (out_routed, stream_us) = run_res?;
                rel_err?;

                let nonfinite = out_routed.iter().filter(|&&b| !bf16_to_f32(b).is_finite()).count();
                if nonfinite != 0 {
                    return Err(format!("blk {blk_idx:02} T={t}: {nonfinite} non-finite output elements"));
                }
                let out_sha = sha256_u16_hex(&out_routed);
                let compact_layout = sched.v2_compact_route_info().map(|(_, _, cw, c1, c2)| {
                    RouteCompactLayout { c_waves: cw, w1_cols: c1, w2_cols: c2 }
                });
                let eff_dispatch = if compact_layout.is_some() {
                    RouteDispatchMode::Compact
                } else {
                    RouteDispatchMode::Static
                };
                let meta = V2RouteMeta {
                    schema_version: ROUTE_CENSUS_SCHEMA_VERSION,
                    block_idx: blk_idx,
                    checkpoint_layer: blk.ffn_ckpt_layer,
                    rows: t,
                    valid_rows: cli.valid_rows.unwrap_or(t),
                    num_experts: cfg.num_experts,
                    top_k: cfg.top_k,
                    slot_rows: vp.slot_rows,
                    n_slots: vp.n_slots,
                    w_exp: vp.w_exp,
                    d_lat: vp.d_lat,
                    d_exp_orig: vp.d_exp_orig,
                    d_exp_live: vp.d_exp_live,
                    dispatch_mode: eff_dispatch,
                    route_source: RouteSource::Routed,
                    compact: compact_layout,
                    input_source: input_source.to_string(),
                    experiment: cli.experiment.clone(),
                    build: env!("CARGO_PKG_VERSION").to_string(),
                };
                let snap = download_v2_snapshot(
                    &mut session,
                    buf,
                    &bump,
                    routes_opt.as_ref(),
                    &sched,
                    meta,
                )?;
                let census = validate_v2_route_snapshot(&snap, Some(&ovf_idx))
                    .map_err(|e| format!("blk {blk_idx:02} T={t} route validation FAILED: {e}"))?;
                let top_ovf = census
                    .correction_hits
                    .as_ref()
                    .and_then(|c| c.top_experts.first())
                    .map_or_else(
                        || "none".into(),
                        |e| format!("e{}:cnt={}evals={}", e.expert_id, e.useful_count, e.total_entry_evals),
                    );
                println!(
                    "  [PASS] blk={blk_idx:02} T={t:<4} H={:<2} disp={:<7} D={:<3} max={:<4}(e{:<3}) S={}/{}/{} dup_pairs={} ovf_hits={} ovf_evals={} top_ovf={} stream_us={stream_us:.1} out_sha={}",
                    vp.slot_rows,
                    eff_dispatch.as_str(),
                    census.distinct_experts_useful,
                    census.max_expert_count_useful,
                    census.max_expert_id_useful,
                    census.occupied_slots_actual,
                    census.occupied_slots_h32_useful,
                    census.occupied_slots_h64_useful,
                    census.same_wave_dup_pairs,
                    census.correction_hits.as_ref().map_or(0, |c| c.total_group_hits),
                    census.correction_hits.as_ref().map_or(0, |c| c.total_entry_evals),
                    top_ovf,
                    &out_sha[..16],
                );
                if let Some(f) = census_file.as_mut() {
                    writeln!(f, "{}", census.to_json_line())
                        .map_err(|e| format!("write census.jsonl: {e}"))?;
                }
                if cli.mode == RouteCaptureMode::Full {
                    if let Some(dir) = &cli.out_dir {
                        let p = dir.join(format!(
                            "route_blk{blk_idx:02}_t{t:04}_{}.json",
                            eff_dispatch.as_str()
                        ));
                        write_dump_file(&p, &snap)?;
                    }
                }

                if let Some((dump_snap, _)) = &replay_dump {
                    if dump_snap.meta.block_idx != blk_idx
                        || dump_snap.meta.rows != t
                        || dump_snap.meta.slot_rows != vp.slot_rows
                        || dump_snap.meta.num_experts != cfg.num_experts
                        || dump_snap.meta.top_k != cfg.top_k
                        || dump_snap.meta.d_lat != cfg.latent_dim
                        || dump_snap.meta.d_exp_orig != cfg.expert_hidden_dim
                        || dump_snap.meta.d_exp_live != vp.d_exp_live
                    {
                        return Err(format!(
                            "replay dump mismatch vs blk={blk_idx:02} T={t} H={} (dump has blk={} T={} H={} E={} K={} d_lat={} d_exp={}/{})",
                            vp.slot_rows,
                            dump_snap.meta.block_idx,
                            dump_snap.meta.rows,
                            dump_snap.meta.slot_rows,
                            dump_snap.meta.num_experts,
                            dump_snap.meta.top_k,
                            dump_snap.meta.d_lat,
                            dump_snap.meta.d_exp_orig,
                            dump_snap.meta.d_exp_live,
                        ));
                    }
                    let forced_rw = dump_snap.rw_in.as_deref().unwrap();
                    let (out_forced, forced_us) = run_forced_v2_replay(
                        &mut session,
                        &kernels,
                        buf,
                        &bump,
                        &cfg,
                        &mw,
                        v2_sp,
                        &sched,
                        sram_arena,
                        s_bi,
                        s_pm,
                        s_out,
                        &dump_snap.ids,
                        forced_rw,
                    )?;
                    let forced_meta = V2RouteMeta {
                        route_source: RouteSource::Forced,
                        dispatch_mode: RouteDispatchMode::Static,
                        compact: None,
                        ..snap.meta.clone()
                    };
                    let forced_snap = download_v2_snapshot(
                        &mut session,
                        buf,
                        &bump,
                        None,
                        &sched,
                        forced_meta,
                    )?;
                    let forced_census = validate_v2_route_snapshot(&forced_snap, Some(&ovf_idx))
                        .map_err(|e| format!("forced replay validation FAILED: {e}"))?;
                    if forced_snap.ids != dump_snap.ids
                        || forced_snap.slot_meta != dump_snap.slot_meta
                        || forced_snap.slot_map != dump_snap.slot_map
                    {
                        return Err("forced replay planner output differs from replay dump".into());
                    }
                    let forced_sha = sha256_u16_hex(&out_forced);
                    let (diffs, first_diff) = first_u16_diff(&out_routed, &out_forced);
                    let stats = compare_bf16_vs_f32(
                        &out_forced,
                        &out_routed.iter().map(|&x| bf16_to_f32(x)).collect::<Vec<_>>(),
                    )?;
                    println!(
                        "  [REPLAY] blk={blk_idx:02} T={t:<4} source=forced diffs={diffs} first_diff={first_diff:?} max_abs={:.6} rel_l2={:.6} cos={:.6} forced_us={forced_us:.1} routed_sha={} forced_sha={}",
                        stats.max_abs,
                        stats.rel_l2,
                        stats.cos,
                        &out_sha[..16],
                        &forced_sha[..16],
                    );
                    if let Some(f) = census_file.as_mut() {
                        writeln!(f, "{}", forced_census.to_json_line())
                            .map_err(|e| format!("write census.jsonl: {e}"))?;
                    }
                }
            }
        }
        Ok(())
    })();

    live_rep.set_phase("closing", "draining and closing v2-route-census session");
    let _looked = reports::last_look(&mut session);
    let close_res = session.close().map_err(|e| format!("close session: {e}"));
    direct_owner::finish_command(res, close_res)
}
