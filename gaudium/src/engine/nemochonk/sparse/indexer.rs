//! Scans the keys of a lane and selects the best, over HBM.

use super::{DSA_IDX_HEAD_DIM, DSA_STAGE1_CHUNK, GAUDI2_FP8_BIAS};
use super::geometry::{DsaGeometry, DsaLayerCache, DsaStep};
use super::steps::{
    bitmap_groups, lower_idx_pack0, lower_idx_pack1, lower_idx_pack2, lower_idx_score,
    lower_idx_select, DsaIndexerWork,
};
use crate::engine::direct_dense;
use crate::engine::direct_graph::Result;
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::Operation;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp8Matrix, Gemm};

/// Lowers the complete indexer scan (MME QK + signed score + exact single-stage or two-stage 1M
/// top-2,048 selection) producing ascending `out_pos {topk, T}`.
#[allow(clippy::too_many_arguments)]
pub fn lower_indexer_scan(
    geom: DsaGeometry,
    rows: u32,
    active_keys: u32,
    coff: u32,
    raw_bf16: bool,
    q_idx: Span,
    w_eff: Span,
    cache: &DsaLayerCache,
    cursor: Span,
    work: &DsaIndexerWork,
    out_pos: Span,
) -> Result<Vec<DsaStep>> {
    if rows == 0 || active_keys == 0 || active_keys > cache.max_len || !active_keys.is_multiple_of(128)
    {
        return Err(format!(
            "lower_indexer_scan invalid rows={rows} active_keys={active_keys} max_len={}",
            cache.max_len
        )
        .into());
    }
    let k_cache = cache
        .idx_k_cache
        .ok_or("lower_indexer_scan called on block without idx_k_cache (Shared block?)")?;
    let m_q = geom.idx_heads * rows;
    let k_row_bytes = if geom.is_fp8_indexer() { 128u64 } else { 256u64 };

    let mme_idx_chunk = |k_start: u32, n_keys: u32, raw_dst: Span| -> Result<Vec<DsaStep>> {
        let k_sub = k_cache.subspan(u64::from(k_start) * k_row_bytes, u64::from(n_keys) * k_row_bytes)?;
        if geom.is_fp8_indexer() && raw_bf16 {
            // Enable hold=true on k=128 panel walks (keeps Q_idx in MME input scratch across 32K
            // columns; measured -25.1% on HL-225, Evidence A).
            let gemms = if direct_dense::panel(m_q) && n_keys >= 512 && n_keys.is_multiple_of(512) {
                let a = Fp8Matrix::new(q_idx.address(), q_idx.bytes(), DSA_IDX_HEAD_DIM, GAUDI2_FP8_BIAS);
                let b = Fp8Matrix::new(k_sub.address(), k_sub.bytes(), DSA_IDX_HEAD_DIM, GAUDI2_FP8_BIAS);
                let c = Bf16Matrix::new(raw_dst.address(), raw_dst.bytes(), n_keys);
                let g = Gemm::fp8_143_panel_nk(m_q, DSA_IDX_HEAD_DIM, n_keys, a, b, c)?;
                let ph = if m_q.is_multiple_of(512) { 512 } else { 256 };
                vec![g
                    .with_panel_walk(ph, n_keys.next_multiple_of(512).min(32_768), true)
                    .ok_or("fp8 panel hold walk rejected")?]
            } else {
                direct_dense::fp8_scores(m_q, DSA_IDX_HEAD_DIM, n_keys, [q_idx, k_sub, raw_dst])?
            };
            Ok(gemms
                .into_iter()
                .map(|g| DsaStep::Product(Operation::Gemm(g)))
                .collect())
        } else if geom.is_fp8_indexer() {
            let ops = direct_dense::fp8_f32_rows(
                m_q,
                DSA_IDX_HEAD_DIM,
                n_keys,
                BLayout::Nk,
                [q_idx, k_sub, raw_dst],
            )?;
            Ok(ops.into_iter().map(DsaStep::Product).collect())
        } else {
            let ops = direct_dense::f32_rows(
                m_q,
                DSA_IDX_HEAD_DIM,
                n_keys,
                BLayout::Nk,
                [q_idx, k_sub, raw_dst],
            )?;
            Ok(ops.into_iter().map(DsaStep::Product).collect())
        }
    };

    let mut steps = Vec::new();
    let ns_pack = geom.pack_ns(rows);
    let use_two_stage = geom.uses_two_stage_scan(active_keys, rows, raw_bf16);

    if !use_two_stage {
        // Single-stage (`<= 65,536` for FP8 `raw_bf16` under fastpath or `rows == 1`, `<= 32,768`
        // otherwise): single-assignment into `work.raw` and `work.ukey`.
        let raw_el = if raw_bf16 { 2u64 } else { 4u64 };
        let chunk_max = if geom.decode_idx_fastpath && raw_bf16 {
            active_keys
        } else {
            DSA_STAGE1_CHUNK.min(active_keys)
        };
        let mut k0 = 0u32;
        while k0 < active_keys {
            let nk = (active_keys - k0).min(chunk_max);
            let raw_off = u64::from(k0) * u64::from(m_q) * raw_el;
            let raw_bytes = u64::from(nk) * u64::from(m_q) * raw_el;
            let raw_sub = work.raw.subspan(raw_off, raw_bytes)?;
            steps.extend(mme_idx_chunk(k0, nk, raw_sub)?);
            let ks_sub = match cache.idx_k_scale {
                Some(ks) => Some(ks.subspan(u64::from(k0) * 4, u64::from(nk) * 4)?),
                None => None,
            };
            if k0 == 0 && nk == active_keys {
                let u_sub = work
                    .ukey
                    .subspan(0, u64::from(active_keys) * u64::from(rows) * 4)?;
                steps.push(lower_idx_score(
                    geom, rows, nk, 0, coff, raw_bf16, raw_sub, w_eff, ks_sub, cursor, u_sub,
                )?);
            } else {
                let u_sub = work.ukey.subspan(u64::from(k0) * 4, u64::from(nk) * 4)?;
                steps.push(lower_idx_score(
                    geom, 1, nk, k0, coff, raw_bf16, raw_sub, w_eff, ks_sub, cursor, u_sub,
                )?);
            }
            k0 += nk;
        }
        let ng = bitmap_groups(active_keys);
        let u_full = work
            .ukey
            .subspan(0, u64::from(active_keys) * u64::from(rows) * 4)?;
        let bm_full = work
            .bm1
            .subspan(0, 64 * u64::from(ng) * u64::from(rows) * 4)?;
        steps.push(lower_idx_select(
            geom.topk,
            rows,
            active_keys,
            1,
            coff,
            0,
            active_keys,
            0,
            u_full,
            cursor,
            bm_full,
        )?);
        steps.push(lower_idx_pack0(
            geom.topk, rows, ng, coff, ns_pack, bm_full, cursor, out_pos,
        )?);
        return Ok(steps);
    }

    // Two-stage (up to 1,048,576 keys): batched 32K chunks -> Stage 1 select+pack -> Stage 2 select+pack!
    let n_chunks = DsaGeometry::stage1_chunks(active_keys);
    let full_chunks = active_keys / DSA_STAGE1_CHUNK;
    let rem_keys = active_keys % DSA_STAGE1_CHUNK;
    let cand_ukey = work
        .cand_ukey
        .ok_or("two-stage indexer requires work.cand_ukey")?;
    let cand_pos = work
        .cand_pos
        .ok_or("two-stage indexer requires work.cand_pos")?;
    let bm2 = work.bm2.ok_or("two-stage indexer requires work.bm2")?;
    let batch_cap = work.chunks_batch.max(1).min(8);

    // Emit Stage-1 batches in monotonically non-decreasing scratch size order:
    // (1) optional trailing partial chunk (< 32K), (2) optional short full-chunk batch (< batch_cap),
    // (3) remaining full `batch_cap`-chunk batches. Because every chunk writes its own disjoint slot
    // in `cand_ukey`/`cand_pos`, order does not change results, while monotonic scratch extents satisfy
    // `Dag::with_tiled_reuse` for both `work.raw` (even batches) and `work.raw_alt` (odd batches).
    // TODO(rusty-bends-overhaul): prove ping-pong `raw`/`raw_alt` banks receive monotonically
    // non-decreasing extents and disjoint MME/score pairs for all `active_keys` and `batch_cap`.
    let mut batch_idx = 0usize;
    let pick_raw = |b_idx: usize| -> Span {
        if geom.decode_idx_fastpath && (b_idx & 1) == 1 {
            work.raw_alt.unwrap_or(work.raw)
        } else {
            work.raw
        }
    };
    if rem_keys > 0 {
        let k_start = full_chunks * DSA_STAGE1_CHUNK;
        let raw_bytes = u64::from(rem_keys) * u64::from(m_q) * if raw_bf16 { 2 } else { 4 };
        let raw_sub = pick_raw(batch_idx).subspan(0, raw_bytes)?;
        batch_idx += 1;
        let ukey_sub = work
            .ukey
            .subspan(0, u64::from(rem_keys) * u64::from(rows) * 4)?;
        let ng_ch = bitmap_groups(rem_keys);
        let bm1_sub = work
            .bm1
            .subspan(0, 64 * u64::from(ng_ch) * u64::from(rows) * 4)?;
        steps.extend(mme_idx_chunk(k_start, rem_keys, raw_sub)?);
        let ks_sub = match cache.idx_k_scale {
            Some(ks) => Some(ks.subspan(u64::from(k_start) * 4, u64::from(rem_keys) * 4)?),
            None => None,
        };
        steps.push(lower_idx_score(
            geom, rows, rem_keys, k_start, coff, raw_bf16, raw_sub, w_eff, ks_sub, cursor, ukey_sub,
        )?);
        steps.push(lower_idx_select(
            geom.topk,
            rows,
            rem_keys,
            1,
            coff,
            full_chunks,
            DSA_STAGE1_CHUNK,
            1,
            ukey_sub,
            cursor,
            bm1_sub,
        )?);
        let ns_s1 = geom.pack_ns(rows);
        steps.push(lower_idx_pack1(
            geom.topk,
            rows,
            ng_ch,
            1,
            n_chunks,
            coff,
            full_chunks,
            rem_keys,
            DSA_STAGE1_CHUNK,
            ns_s1,
            bm1_sub,
            ukey_sub,
            cursor,
            cand_ukey,
            cand_pos,
        )?);
    }

    let mut ch = 0u32;
    let first_b = full_chunks % batch_cap;
    while ch < full_chunks {
        let b = if ch == 0 && first_b > 0 {
            first_b
        } else {
            (full_chunks - ch).min(batch_cap)
        };
        let k_start = ch * DSA_STAGE1_CHUNK;
        let nk_batch = b * DSA_STAGE1_CHUNK;
        let raw_bytes = u64::from(nk_batch) * u64::from(m_q) * if raw_bf16 { 2 } else { 4 };
        let raw_sub = pick_raw(batch_idx).subspan(0, raw_bytes)?;
        batch_idx += 1;
        let ukey_sub = work
            .ukey
            .subspan(0, u64::from(nk_batch) * u64::from(rows) * 4)?;
        let ng_ch = bitmap_groups(DSA_STAGE1_CHUNK);
        let bm1_sub = work
            .bm1
            .subspan(0, 64 * u64::from(ng_ch) * u64::from(b) * u64::from(rows) * 4)?;
        steps.extend(mme_idx_chunk(k_start, nk_batch, raw_sub)?);
        let ks_sub = match cache.idx_k_scale {
            Some(ks) => Some(ks.subspan(u64::from(k_start) * 4, u64::from(nk_batch) * 4)?),
            None => None,
        };
        steps.push(lower_idx_score(
            geom, rows, nk_batch, k_start, coff, raw_bf16, raw_sub, w_eff, ks_sub, cursor, ukey_sub,
        )?);
        steps.push(lower_idx_select(
            geom.topk,
            rows,
            DSA_STAGE1_CHUNK,
            b,
            coff,
            ch,
            DSA_STAGE1_CHUNK,
            1,
            ukey_sub,
            cursor,
            bm1_sub,
        )?);
        let ns_s1 = geom.pack_ns(b * rows);
        steps.push(lower_idx_pack1(
            geom.topk,
            rows,
            ng_ch,
            b,
            n_chunks,
            coff,
            ch,
            DSA_STAGE1_CHUNK,
            DSA_STAGE1_CHUNK,
            ns_s1,
            bm1_sub,
            ukey_sub,
            cursor,
            cand_ukey,
            cand_pos,
        )?);
        ch += b;
    }

    let n_cand = n_chunks * geom.topk;
    let ng2 = bitmap_groups(n_cand);
    steps.push(lower_idx_select(
        geom.topk, rows, n_cand, 1, coff, 0, n_cand, 2, cand_ukey, cursor, bm2,
    )?);
    steps.push(lower_idx_pack2(
        geom.topk, rows, ng2, n_cand, coff, ns_pack, bm2, cand_pos, cursor, out_pos,
    )?);
    Ok(steps)
}
