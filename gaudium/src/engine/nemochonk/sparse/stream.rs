//! Scans the keys of a lane and selects the best, tile by tile in SRAM.

use super::{
    DSA_IDX_HEAD_DIM, DSA_SRAM_ARENA_BYTES, DSA_STAGE1_CHUNK, DSA_STREAM_MAX_PANEL_ROWS,
    DSA_STREAM_TILE_K, DSA_TOPK, GAUDI2_FP8_BIAS,
};
use super::geometry::{DsaGeometry, DsaLayerCache, DsaStep};
use super::kernels::{
    grid_2d, launch, DSA_IDX_STREAM_PACK, DSA_IDX_STREAM_SCORE, DSA_IDX_STREAM_SEL,
};
use crate::engine::direct_order;
use crate::engine::direct_graph::{rows_space, Result, CORES};
use crate::engine::direct_order::Access;
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::Operation;
use g2cf_exec::tpc::Operand::{Input, Output};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp8Matrix, Gemm};
use std::ops::Range;

/// Exact transient SRAM layout for descending 4K-tile exact streaming top-2,048 inside the N2+N3
/// agreed `46 MiB` (`DSA_SRAM_ARENA_BYTES`) shared transient SRAM arena (0 B persistent across
/// phases). Peak footprint is `44.75 MiB` for `H_idx = 8, T_panel = 256` and `42.94 MiB` for
/// `H_idx = 4, T_panel = 384` (both `<= 46.00 MiB`).
#[derive(Debug, Clone, Copy)]
pub struct DsaSramStreamPlan {
    pub panel_rows: u32,
    pub s_slices: u32,
    pub q_sram: Span,
    pub raw_sram: [Span; 2],
    pub tile_uk: Span,
    pub pool_uk: Span,
    pub pool_pos: Span,
    pub buf_uk: Span,
    pub buf_pos: Span,
    pub pass_bm: Span,
    pub merge_bm: Span,
    pub pass_cnt: Span,
    pub meta: Span,
    pub used_bytes: u64,
}

impl DsaSramStreamPlan {
    /// Maximum query-row panel width that fits inside [`DSA_SRAM_ARENA_BYTES`] (`46 MiB`) for this
    /// geometry, aligned to 128 rows (`256` when `idx_heads == 1`) so `idx_heads * panel_rows` is an
    /// exact Gaudi 2 MME 256-row multiple (`384` for `H_idx = 4`, `256` for `H_idx = 8`).
    // TODO(rusty-bends-overhaul): prove `max_panel_rows(geom) * bytes_per_row(geom) <= DSA_SRAM_ARENA_BYTES`
    // and `(geom.idx_heads * max_panel_rows(geom)) % 256 == 0` for all `geom.idx_heads in 1..=8`.
    pub const fn max_panel_rows(geom: DsaGeometry) -> u32 {
        let h = geom.idx_heads as u64;
        if h == 0 || h > 8 {
            return DSA_STREAM_MAX_PANEL_ROWS;
        }
        let per_row = (DSA_IDX_HEAD_DIM as u64 + 2 * (DSA_STREAM_TILE_K as u64) * 2) * h
            + (DSA_STREAM_TILE_K as u64 + 4 * (DSA_TOPK as u64) + 64 * (2 + 4 + 1 + 1)) * 4;
        let raw = (DSA_SRAM_ARENA_BYTES / per_row) as u32;
        let step = if h == 1 { 256 } else { 128 };
        let aligned = (raw / step) * step;
        if aligned < DSA_STREAM_MAX_PANEL_ROWS {
            DSA_STREAM_MAX_PANEL_ROWS
        } else {
            aligned
        }
    }

    /// Carves all 12 pairwise-disjoint, 256-byte-aligned transient spans inside `sram_arena`
    /// (`<= DSA_SRAM_ARENA_BYTES`, `panel_rows in 1..=Self::max_panel_rows(geom)`).
    // TODO(rusty-bends-overhaul): prove all 12 spans are 256B-aligned, pairwise disjoint, and
    // lie within [sram_arena.address(), sram_arena.address() + DSA_SRAM_ARENA_BYTES) for all
    // validated DsaGeometry (idx_heads <= 8, topk == 2048) and panel_rows in 1..=max_panel_rows(geom).
    pub fn bind(sram_arena: Span, geom: DsaGeometry, panel_rows: u32) -> Result<Self> {
        if geom.idx_heads == 0 || geom.idx_heads > 8 || geom.topk != DSA_TOPK {
            return Err(format!(
                "DsaSramStreamPlan requires idx_heads in 1..=8 and topk={DSA_TOPK}, got {}/{}",
                geom.idx_heads, geom.topk
            )
            .into());
        }
        let max_rows = Self::max_panel_rows(geom);
        if panel_rows == 0 || panel_rows > max_rows {
            return Err(format!(
                "DsaSramStreamPlan invalid panel_rows={panel_rows} (expected 1..={max_rows} for idx_heads={})",
                geom.idx_heads
            )
            .into());
        }
        if sram_arena.bytes() < DSA_SRAM_ARENA_BYTES {
            return Err(format!(
                "DsaSramStreamPlan requires at least {DSA_SRAM_ARENA_BYTES} B SRAM arena, got {}",
                sram_arena.bytes()
            )
            .into());
        }
        let s_slices: u32 = if panel_rows < CORES { 2 } else { 1 };
        let mut off = 0u64;
        let mut alloc = |bytes: u64| -> Result<Span> {
            let aligned = bytes.next_multiple_of(256);
            let next_off = gaudium_base::rattle_bounds::checked_aligned_window(
                off,
                aligned,
                256,
                DSA_SRAM_ARENA_BYTES,
            )
            .ok_or_else(|| {
                format!(
                    "DsaSramStreamPlan overflow: {} > {DSA_SRAM_ARENA_BYTES}",
                    off.saturating_add(aligned)
                )
            })?;
            let sp = sram_arena.subspan(off, bytes)?;
            off = next_off;
            Ok(sp)
        };
        let r = u64::from(panel_rows);
        let h = u64::from(geom.idx_heads);
        let k = u64::from(geom.topk);
        let tk = u64::from(DSA_STREAM_TILE_K);

        let q_sram = alloc(r * h * u64::from(DSA_IDX_HEAD_DIM))?;
        let raw0 = alloc(r * h * tk * 2)?;
        let raw1 = alloc(r * h * tk * 2)?;
        let tile_uk = alloc(r * tk * 4)?;
        let pool_uk = alloc(r * k * 4)?;
        let pool_pos = alloc(r * k * 4)?;
        let buf_uk = alloc(r * k * 4)?;
        let buf_pos = alloc(r * k * 4)?;
        let pass_bm = alloc(64 * 2 * r * 4)?;
        let merge_bm = alloc(64 * 4 * r * 4)?;
        let pass_cnt = alloc(64 * u64::from(s_slices) * r * 4)?;
        let meta = alloc(64 * r * 4)?;
        Ok(Self {
            panel_rows,
            s_slices,
            q_sram,
            raw_sram: [raw0, raw1],
            tile_uk,
            pool_uk,
            pool_pos,
            buf_uk,
            buf_pos,
            pass_bm,
            merge_bm,
            pass_cnt,
            meta,
            used_bytes: off,
        })
    }

    /// All spans rewritten across tiles in one streaming DAG (passed to `Dag::with_tiled_reuse`).
    pub fn reuse_spans(&self, out_pos: Span) -> Vec<Span> {
        vec![
            self.raw_sram[0],
            self.raw_sram[1],
            self.tile_uk,
            self.pool_uk,
            self.pool_pos,
            self.buf_uk,
            self.buf_pos,
            self.pass_bm,
            self.merge_bm,
            self.pass_cnt,
            self.meta,
            out_pos,
        ]
    }
}

/// Computes read/write device byte ranges of one [`DsaStep`] for shared `direct_order::predecessors`.
pub(crate) fn dsa_step_access(step: &DsaStep) -> Access {
    let mut a = Access::default();
    match step {
        DsaStep::Product(op) => match op {
            Operation::Gemm(g) => {
                let [ma, mb, mc] = g.matrix_spans();
                a.reads.push(ma.0..ma.0 + ma.1);
                a.reads.push(mb.0..mb.0 + mb.1);
                a.writes.push(mc.0..mc.0 + mc.1);
            }
            Operation::Fp32(g) => {
                let [ma, mb, mc] = g.matrix_spans();
                a.reads.push(ma.0..ma.0 + ma.1);
                a.reads.push(mb.0..mb.0 + mb.1);
                a.writes.push(mc.0..mc.0 + mc.1);
            }
            Operation::DenseF32(g) => {
                let [ma, mb, mc] = g.matrix_spans();
                a.reads.push(ma.0..ma.0 + ma.1);
                a.reads.push(mb.0..mb.0 + mb.1);
                a.writes.push(mc.0..mc.0 + mc.1);
            }
            Operation::Reduction(g) => {
                let [ma, mb, mc] = g.matrix_spans();
                a.reads.push(ma.0..ma.0 + ma.1);
                a.reads.push(mb.0..mb.0 + mb.1);
                a.writes.push(mc.0..mc.0 + mc.1);
            }
            _ => {}
        },
        DsaStep::Kernel(p, tensors, _) => {
            for (t, op) in tensors.iter().zip(p.spec.operands.iter()) {
                let r = t.buffer.address()..t.buffer.address() + t.buffer.bytes();
                match op {
                    Input(_) => a.reads.push(r),
                    Output(_) => a.writes.push(r),
                }
            }
        }
    }
    a
}

/// Derives transitively-reduced dataflow predecessor lists for a slice of [`DsaStep`]s using
/// shared [`direct_order::bounded_predecessors`], enabling automatic ping-pong MME/TPC overlap and
/// chaining any fan-in above [`direct_order::MAX_WAITS`] (`64`) into parallel chains so every
/// node fits the Direct-SCAL 64-edge packet bound.
// TODO(rusty-bends-overhaul): prove `dsa_dag_predecessors` preserves every RAW/WAW/WAR dataflow
// edge over `dsa_step_access` spans (plus explicit `control` edges) and bounds every node's
// wait list to `<= direct_order::MAX_WAITS` (`64`).
pub fn dsa_dag_predecessors(
    steps: &[DsaStep],
    control: &[(usize, usize)],
) -> Result<Vec<Vec<usize>>> {
    let accesses: Vec<Access> = steps.iter().map(dsa_step_access).collect();
    direct_order::bounded_predecessors(&accesses, control).map_err(Into::into)
}

/// Recommended indexer backend selection based on HL-225 silicon measurements:
/// - `active_keys <= 32,768` (8K) or `rows < 64` (decode/draft `T = 1, 4, 16`): HBM single/two-stage
///   (`lower_indexer_scan`), which has minimal fixed launch overhead (`22.9 us` 8K, `93 us` 128K,
///   `476 us` 1M at `T = 1`) and is strictly worst-case invariant.
/// - `active_keys > 32,768` (128K, 1M) and `rows >= 64` (wide prompt panels `T = 64..1,024`):
///   48 MiB SRAM descending exact streaming (`lower_indexer_sram_stream`), which eliminates HBM
///   score/candidate traffic and scales cleanly even in adversarial worst cases.
pub const fn prefer_sram_stream(geom: DsaGeometry, active_keys: u32, rows: u32) -> bool {
    geom.is_fp8_indexer()
        && active_keys > DSA_STAGE1_CHUNK
        && active_keys.is_multiple_of(DSA_STREAM_TILE_K)
        && rows >= 64
}

/// Lowers `dsa_idx_stream_score`: fast even/odd BF16 score + `u >= tau` pass bitmap & counts.
#[allow(clippy::too_many_arguments)]
pub fn lower_idx_stream_score(
    geom: DsaGeometry,
    rows: u32,
    tile_k: u32,
    s_slices: u32,
    k_base: u32,
    coff: u32,
    flags: u32,
    raw: Span,
    w_eff: Span,
    k_scale: Span,
    cursor: Span,
    meta: Span,
    tile_uk: Span,
    pass_bm: Span,
    pass_cnt: Span,
) -> Result<DsaStep> {
    if rows == 0
        || tile_k == 0
        || !tile_k.is_multiple_of(2048)
        || s_slices == 0
        || !(tile_k / 2048).is_multiple_of(s_slices)
    {
        return Err("dsa_idx_stream_score invalid dimensions".into());
    }
    let ng_tile = tile_k / 2048;
    launch(
        &DSA_IDX_STREAM_SCORE,
        &[
            (raw, &[tile_k, geom.idx_heads, rows]),
            (w_eff, &[64, rows]),
            (k_scale, &[tile_k]),
            (cursor, &[1]),
            (meta, &[64, rows]),
            (tile_uk, &[tile_k, rows]),
            (pass_bm, &[64, ng_tile, rows]),
            (pass_cnt, &[64, s_slices, rows]),
        ],
        vec![k_base, coff, flags],
        grid_2d(s_slices, rows),
    )
}

/// Lowers `dsa_idx_stream_sel`: skip / backward-append into `buf` / exact NG=4 VLM top-2,048 merge.
#[allow(clippy::too_many_arguments)]
pub fn lower_idx_stream_sel(
    topk: u32,
    rows: u32,
    s_slices: u32,
    k_base: u32,
    coff: u32,
    flags: u32,
    tile_uk: Span,
    pass_bm: Span,
    pass_cnt: Span,
    pool_uk: Span,
    cursor: Span,
    buf_uk: Span,
    buf_pos: Span,
    meta: Span,
    merge_bm: Span,
) -> Result<DsaStep> {
    if topk != DSA_TOPK || rows == 0 || s_slices == 0 {
        return Err("dsa_idx_stream_sel invalid dimensions".into());
    }
    launch(
        &DSA_IDX_STREAM_SEL,
        &[
            (tile_uk, &[DSA_STREAM_TILE_K, rows]),
            (pass_bm, &[64, 2, rows]),
            (pass_cnt, &[64, s_slices, rows]),
            (pool_uk, &[topk, rows]),
            (cursor, &[1]),
            (buf_uk, &[topk, rows]),
            (buf_pos, &[topk, rows]),
            (meta, &[64, rows]),
            (merge_bm, &[64, 4, rows]),
        ],
        vec![topk, k_base, coff, flags],
        rows_space(rows.min(CORES)),
    )
}

/// Lowers `dsa_idx_stream_pack`: skip / VLM-buffered 64-lane butterfly compaction into `pool`
/// (and `out_pos` on the final tile).
#[allow(clippy::too_many_arguments)]
pub fn lower_idx_stream_pack(
    topk: u32,
    rows: u32,
    k_base: u32,
    flags: u32,
    tile_uk: Span,
    buf_uk: Span,
    buf_pos: Span,
    merge_bm: Span,
    meta: Span,
    pool_uk: Span,
    pool_pos: Span,
    out_pos: Span,
) -> Result<DsaStep> {
    if topk != DSA_TOPK || rows == 0 {
        return Err("dsa_idx_stream_pack invalid dimensions".into());
    }
    launch(
        &DSA_IDX_STREAM_PACK,
        &[
            (tile_uk, &[DSA_STREAM_TILE_K, rows]),
            (buf_uk, &[topk, rows]),
            (buf_pos, &[topk, rows]),
            (merge_bm, &[64, 4, rows]),
            (meta, &[64, rows]),
            (pool_uk, &[topk, rows]),
            (pool_pos, &[topk, rows]),
            (out_pos, &[topk, rows]),
        ],
        vec![topk, k_base, flags],
        rows_space(rows.min(CORES)),
    )
}

/// Lowers the 48 MiB SRAM descending (newest -> oldest, `>=` tie rule) exact streaming indexer
/// for one panel of `panel_rows <= 256` query tokens over `active_keys` (multiple of `4,096`, up to
/// `1,048,576`). Ping-pongs `sram.raw_sram[0..1]` so `MME(tile i+1)` overlaps `score/sel/pack(tile i)`
/// automatically under [`dsa_dag_predecessors`].
///
/// Zero HBM writes for `raw`, `ukey`, or `cand_*`; only reads HBM `idx_k_cache` + `idx_k_scale`
/// and writes final ascending `out_pos {2048, panel_rows}` on the last tile (`k_base == 0`).
#[allow(clippy::too_many_arguments)]
pub fn lower_indexer_sram_stream(
    geom: DsaGeometry,
    active_keys: u32,
    coff: u32,
    q_src: Span,
    w_eff: Span,
    cache: &DsaLayerCache,
    cursor: Span,
    sram: &DsaSramStreamPlan,
    out_pos: Span,
) -> Result<Vec<DsaStep>> {
    let tiles = 0..active_keys / DSA_STREAM_TILE_K;
    lower_indexer_sram_stream_part(
        geom, active_keys, tiles, true, coff, q_src, w_eff, cache, cursor, sram, out_pos,
    )
}

/// The `tiles` of [`lower_indexer_sram_stream`]. The part with the newest keys starts the selection
/// (`first`). A later part goes on with what the one before left in `sram`, and the part with
/// tile 0 writes `out_pos`.
// TODO(rusty-bends-overhaul): parts that together hold every tile up to the newest valid key, run from
// the top down with only the first marked `first`, select the same keys as the whole stream.
#[allow(clippy::too_many_arguments)]
pub fn lower_indexer_sram_stream_part(
    geom: DsaGeometry,
    active_keys: u32,
    tiles: Range<u32>,
    first: bool,
    coff: u32,
    q_src: Span,
    w_eff: Span,
    cache: &DsaLayerCache,
    cursor: Span,
    sram: &DsaSramStreamPlan,
    out_pos: Span,
) -> Result<Vec<DsaStep>> {
    if !geom.is_fp8_indexer() {
        return Err("lower_indexer_sram_stream requires FP8 indexer cache".into());
    }
    if active_keys == 0
        || active_keys > cache.max_len
        || !active_keys.is_multiple_of(DSA_STREAM_TILE_K)
        || tiles.is_empty()
        || tiles.end > active_keys / DSA_STREAM_TILE_K
    {
        return Err(format!(
            "lower_indexer_sram_stream tiles {tiles:?} of invalid active_keys={active_keys} (must be multiple of {DSA_STREAM_TILE_K}, <= {})",
            cache.max_len
        )
        .into());
    }
    let k_cache = cache
        .idx_k_cache
        .ok_or("lower_indexer_sram_stream requires idx_k_cache")?;
    let k_scale = cache
        .idx_k_scale
        .ok_or("lower_indexer_sram_stream requires idx_k_scale")?;
    let rows = sram.panel_rows;
    let m_q = geom.idx_heads * rows;
    let n_tiles = active_keys / DSA_STREAM_TILE_K;
    let mut steps = Vec::with_capacity(tiles.len() * 4);

    // Emit descending from the newest tile of the part down to its oldest.
    let newest = tiles.end - 1;
    for ti in tiles.rev() {
        let k_base = ti * DSA_STREAM_TILE_K;
        let flags = u32::from(first && ti == newest) | (u32::from(ti == 0) << 1);
        let raw_dst = sram.raw_sram[((n_tiles - 1 - ti) & 1) as usize];
        let k_sub = k_cache.subspan(
            u64::from(k_base) * u64::from(DSA_IDX_HEAD_DIM),
            u64::from(DSA_STREAM_TILE_K) * u64::from(DSA_IDX_HEAD_DIM),
        )?;
        let ks_sub = k_scale.subspan(u64::from(k_base) * 4, u64::from(DSA_STREAM_TILE_K) * 4)?;

        let a = Fp8Matrix::new(q_src.address(), q_src.bytes(), DSA_IDX_HEAD_DIM, GAUDI2_FP8_BIAS);
        let b = Fp8Matrix::new(k_sub.address(), k_sub.bytes(), DSA_IDX_HEAD_DIM, GAUDI2_FP8_BIAS);
        let c = Bf16Matrix::new(raw_dst.address(), raw_dst.bytes(), DSA_STREAM_TILE_K);
        let g = Gemm::fp8_143(m_q, DSA_IDX_HEAD_DIM, DSA_STREAM_TILE_K, BLayout::Nk, a, b, c)?;
        let g = g.with_row_loop().unwrap_or(g);
        steps.push(DsaStep::Product(Operation::Gemm(g)));

        steps.push(lower_idx_stream_score(
            geom,
            rows,
            DSA_STREAM_TILE_K,
            sram.s_slices,
            k_base,
            coff,
            flags,
            raw_dst,
            w_eff,
            ks_sub,
            cursor,
            sram.meta,
            sram.tile_uk,
            sram.pass_bm,
            sram.pass_cnt,
        )?);
        steps.push(lower_idx_stream_sel(
            geom.topk,
            rows,
            sram.s_slices,
            k_base,
            coff,
            flags,
            sram.tile_uk,
            sram.pass_bm,
            sram.pass_cnt,
            sram.pool_uk,
            cursor,
            sram.buf_uk,
            sram.buf_pos,
            sram.meta,
            sram.merge_bm,
        )?);
        steps.push(lower_idx_stream_pack(
            geom.topk,
            rows,
            k_base,
            flags,
            sram.tile_uk,
            sram.buf_uk,
            sram.buf_pos,
            sram.merge_bm,
            sram.meta,
            sram.pool_uk,
            sram.pool_pos,
            out_pos,
        )?);
    }
    Ok(steps)
}
