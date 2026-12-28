//! One launch for each kernel: shapes, scalars and index space.

use super::{
    DSA_CONTIG_KV_MAX_KEYS, DSA_HEAD_DIM, DSA_IDX_HEAD_DIM, DSA_SINGLE_STAGE_MAX, DSA_STAGE1_CHUNK,
};
use super::geometry::{DsaGeometry, DsaStep};
use super::kernels::{
    grid_2d, launch, DSA_GATHER_BF16, DSA_GATHER_FP8, DSA_GATHER_FP8_MME, DSA_IDX_PACK0,
    DSA_IDX_PACK1, DSA_IDX_PACK2, DSA_IDX_PREP_BF16, DSA_IDX_PREP_FP8, DSA_IDX_SCORE_BF16,
    DSA_IDX_SCORE_FP8, DSA_IDX_SCORE_RAW16, DSA_IDX_SELECT, DSA_KV_REPACK_FP8, DSA_KV_UNPACK_BF16,
    DSA_KV_WRITE_BF16, DSA_KV_WRITE_FP8, DSA_KV_ZERO_TAIL_BF16, DSA_LAYERNORM, DSA_OUT,
    DSA_Q_QUANT_FP8, DSA_SOFTMAX, DSA_SOFTMAX_FP8, DSA_SOFTMAX_LINEAR, DSA_SOFTMAX_MASKED_BF16,
    DSA_SOFTMAX_MASKED_FP8,
};
use crate::engine::direct_graph::{rows_space, Result, CORES};
use g2cf_exec::arena::Span;

/// Scratch layout for one indexer scan over `active_keys` (single-stage or 32K-chunked two-stage).
#[derive(Debug, Clone, Copy)]
pub struct DsaIndexerWork {
    /// Number of 32K Stage-1 chunks processed per batch in two-stage mode (`1..=8`, so
    /// `chunks_batch * 32_768 <= 262_144` fits one MME product and saturates all 24 TPCs).
    /// Ignored in single-stage mode; `0` defaults to `1`.
    pub chunks_batch: u32,
    /// Batch MME raw scores: `{batch_keys, H_idx, T}` (F32 or BF16 if `raw_bf16`).
    pub raw: Span,
    /// Optional second ping-pong MME raw buffer (same shape as `raw`) for two-stage scans with
    /// `>= 2` Stage-1 batches when `decode_idx_fastpath` is enabled. Alternating MME writes
    /// between `raw` and `raw_alt` removes the `score(b) -> MME(b+1)` WAR dependency so
    /// `MME(b+1)` overlaps `score/sel1/pack1(b)` under [`super::dsa_dag_predecessors`].
    pub raw_alt: Option<Span>,
    /// Batch monotonic unsigned sort keys: `{batch_keys, T}` (I32).
    pub ukey: Span,
    /// Stage 1 / single-stage transposed bitmap: `{64, NG1, chunks_batch, T}` (I32).
    pub bm1: Span,
    /// Stage 2 candidate ukeys (`{topk, n_chunks, T}` I32) when two-stage, else unused.
    pub cand_ukey: Option<Span>,
    /// Stage 2 candidate original positions (`{topk, n_chunks, T}` I32) when two-stage, else unused.
    pub cand_pos: Option<Span>,
    /// Stage 2 transposed bitmap (`{64, NG2, 1, T}` I32) when two-stage, else unused.
    pub bm2: Option<Span>,
}

/// Whether `(active_keys, rows, raw_bf16)` uses the two-stage 32K-chunked pipeline under the
/// long-context decode index fast path (`GAUDIUM_NEMO_IDX_FASTPATH=1`).
///
/// - `active_keys > 65,536`: always two-stage (`dsa_idx_select` 80 KiB VLM holds `<= 65,536`).
/// - `32,768 < active_keys <= 65,536`: single-stage when `rows == 1` OR `raw_bf16 == true`
///   (FP8 indexer, where `fp8_scores` handles `N <= 262,144` in one pass and `dsa_idx_select`
///   mode 0 selects `<= 65,536` directly for any `rows`, eliminating `pack1`, `sel2`, `pack2`,
///   and Stage-2 candidate buffers with identical rounding and tie-breaking). FP32 raw scores
///   (`!raw_bf16`, BF16 indexer) with `rows > 1` stay two-stage to bound 32K MME scratch.
pub const fn indexer_uses_two_stage(active_keys: u32, rows: u32, raw_bf16: bool) -> bool {
    active_keys > DSA_SINGLE_STAGE_MAX
        || (active_keys > DSA_STAGE1_CHUNK && rows > 1 && !raw_bf16)
}

/// Number of sequential Stage-1 batches emitted by two-stage [`super::lower_indexer_scan`] for
/// `active_keys` and `batch_cap` (clamped to `1..=8`).
// TODO(rusty-bends-overhaul): prove `indexer_two_stage_batches(active_keys, batch_cap)` equals
// the exact Stage-1 batch count emitted by `lower_indexer_scan` for every `active_keys > 0`
// (including partial trailing chunks `active_keys % 32_768 > 0` and short leading full batches).
pub const fn indexer_two_stage_batches(active_keys: u32, batch_cap: u32) -> u32 {
    let cap = if batch_cap == 0 {
        1
    } else if batch_cap > 8 {
        8
    } else {
        batch_cap
    };
    let full = active_keys / DSA_STAGE1_CHUNK;
    let rem = if active_keys % DSA_STAGE1_CHUNK > 0 { 1 } else { 0 };
    rem + full.div_ceil(cap)
}

/// Baseline `chunks_batch` (`1..=8`) for two-stage 1M scanning at `rows` query tokens when
/// `GAUDIUM_NEMO_IDX_FASTPATH` is OFF.
pub const fn default_chunks_batch(rows: u32, n_chunks: u32) -> u32 {
    let want = if rows <= 2 {
        8
    } else if rows <= 6 {
        4
    } else if rows <= 16 {
        2
    } else {
        1
    };
    if want < n_chunks {
        want
    } else if n_chunks == 0 {
        1
    } else {
        n_chunks
    }
}

/// Like [`default_chunks_batch`], but with 3 or 4 rows as many chunks as fill all 24 cores.
///
/// The select and pack launches of Stage 1 have one piece of work per chunk and row. With four
/// chunks of four rows 16 of the 24 cores work, and a launch lasts as long as with 24 pieces.
/// Every chunk writes candidates of its own, so the size of a batch changes no result.
// TODO(rusty-bends-overhaul): rows * even_chunks_batch(rows, n) <= 24 for rows in 3..=6, and the
// result lies in 1..=8 and is at most max(n, 1).
pub const fn even_chunks_batch(rows: u32, n_chunks: u32) -> u32 {
    if rows != 3 && rows != 4 {
        return default_chunks_batch(rows, n_chunks);
    }
    let want = CORES / rows;
    if n_chunks == 0 {
        1
    } else if want < n_chunks {
        want
    } else {
        n_chunks
    }
}

/// 24-TPC-balanced `chunks_batch` (`1..=8`, keeping `chunks_batch * 32_768 <= 262_144`) for
/// two-stage 1M scanning under `GAUDIUM_NEMO_IDX_FASTPATH=1`. Targets exact multiples of
/// `CORES = 24` (`T=3 -> 8x3=24`, `T=4 -> 6x4=24`, `T=6 -> 4x6=24`, `T=8 -> 3x8=24`,
/// `T=12 -> 2x12=24`, `T=16 -> 3x16=48=2x24`) so `dsa_idx_select(m1)` and `dsa_idx_pack1` avoid
/// 16/24-core underutilization and partial wave tails.
pub const fn fastpath_chunks_batch(rows: u32, n_chunks: u32) -> u32 {
    let want = if rows <= 3 {
        8
    } else if rows == 4 {
        6
    } else if rows <= 6 {
        4
    } else if rows <= 8 {
        3
    } else if rows <= 12 {
        2
    } else if rows <= 16 {
        3
    } else {
        1
    };
    if want < n_chunks {
        want
    } else if n_chunks == 0 {
        1
    } else {
        n_chunks
    }
}

/// Balanced `NS` output-slice factor for `dsa_idx_pack{0,1,2}` across `CORES = 24` TPCs.
/// Keeps exact `24 / work_items` when `work_items` divides 24, and upgrades partial waves
/// (`work_items in {16, 32}` -> `NS = 3` -> `48 / 96` exact multiples of 24) so 33% of TPCs
/// never idle on `pack1`/`pack2`.
// TODO(rusty-bends-overhaul): prove `1 <= balanced_pack_ns(w, topk) <= (topk / 64).min(CORES)`
// so `dsa_idx_pack{0,1,2}` vector-slice ranges `[r0, r1)` partition `[0, topk)` disjointly.
pub const fn balanced_pack_ns(work_items: u32, topk: u32) -> u32 {
    let max_ns = if topk >= 64 {
        let nv = topk / 64;
        if nv < CORES { nv } else { CORES }
    } else {
        1
    };
    if work_items == 0 {
        return 1;
    }
    if work_items < CORES && CORES.is_multiple_of(work_items) {
        let q = CORES / work_items;
        return if q <= max_ns { q } else { max_ns };
    }
    if work_items.is_multiple_of(CORES) {
        return 1;
    }
    let mut a = work_items;
    let mut b = CORES;
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    let mult = CORES / a;
    if mult <= 3 && work_items * mult <= 96 && mult <= max_ns {
        mult
    } else {
        let q = CORES / work_items;
        if q == 0 {
            1
        } else if q <= max_ns {
            q
        } else {
            max_ns
        }
    }
}

/// Computes `NG` (number of 2,048-item bitmap groups, 4-group aligned) for `n_cand` candidates.
pub const fn bitmap_groups(n_cand: u32) -> u32 {
    n_cand.div_ceil(8192) * 4
}

/// Lowers `dsa_layernorm` (`indexer.q_input_norm`: LayerNorm over `dim` with weight + bias).
pub fn lower_layernorm(
    geom: DsaGeometry,
    rows: u32,
    x: Span,
    w: Span,
    b: Span,
    y: Span,
) -> Result<DsaStep> {
    if rows == 0 {
        return Err("dsa_layernorm requires rows >= 1".into());
    }
    launch(
        &DSA_LAYERNORM,
        &[
            (x, &[geom.dim, rows]),
            (w, &[geom.dim]),
            (b, &[geom.dim]),
            (y, &[geom.dim, rows]),
        ],
        vec![geom.idx_norm_eps.to_bits()],
        rows_space(rows),
    )
}

/// Lowers `dsa_idx_prep` (FP8 or BF16 indexer): `k_norm` LayerNorm + UE8M0 quantization +
/// `k_cache`/`k_scale` write + `q_out` quant + signed `w_eff` fold.
#[allow(clippy::too_many_arguments)]
pub fn lower_idx_prep(
    geom: DsaGeometry,
    rows: u32,
    w_stride: u32,
    max_len: u32,
    coff: u32,
    q_raw: Span,
    k_raw: Span,
    w_raw: Span,
    k_norm_w: Span,
    k_norm_b: Span,
    cursor: Span,
    q_out: Span,
    w_eff_out: Span,
    k_cache: Span,
    k_scale_cache: Option<Span>,
) -> Result<DsaStep> {
    if rows == 0 || w_stride < geom.idx_heads || max_len == 0 {
        return Err("dsa_idx_prep invalid rows, w_stride, or max_len".into());
    }
    let scalars = vec![
        geom.idx_heads,
        coff,
        geom.idx_norm_eps.to_bits(),
        geom.idx_weights_scale.to_bits(),
    ];
    if geom.is_fp8_indexer() {
        let ks = k_scale_cache
            .ok_or("dsa_idx_prep FP8 indexer requires k_scale_cache span")?;
        launch(
            &DSA_IDX_PREP_FP8,
            &[
                (q_raw, &[DSA_IDX_HEAD_DIM * geom.idx_heads, rows]),
                (k_raw, &[DSA_IDX_HEAD_DIM, rows]),
                (w_raw, &[w_stride, rows]),
                (k_norm_w, &[DSA_IDX_HEAD_DIM]),
                (k_norm_b, &[DSA_IDX_HEAD_DIM]),
                (cursor, &[1]),
                (q_out, &[DSA_IDX_HEAD_DIM, geom.idx_heads * rows]),
                (w_eff_out, &[64, rows]),
                (k_cache, &[DSA_IDX_HEAD_DIM, max_len]),
                // TODO(rusty-bends-overhaul): prove `{1, max_len}` has the exact same `max_len * 4`
                // byte footprint and element address `slot * 4` as `{max_len}` while letting
                // `v_f32_st_tnsr({0, slot})` hardware-cull lanes `1..63` with `partialStore == 0`.
                (ks, &[1, max_len]),
            ],
            scalars,
            rows_space(rows),
        )
    } else {
        launch(
            &DSA_IDX_PREP_BF16,
            &[
                (q_raw, &[DSA_IDX_HEAD_DIM * geom.idx_heads, rows]),
                (k_raw, &[DSA_IDX_HEAD_DIM, rows]),
                (w_raw, &[w_stride, rows]),
                (k_norm_w, &[DSA_IDX_HEAD_DIM]),
                (k_norm_b, &[DSA_IDX_HEAD_DIM]),
                (cursor, &[1]),
                (q_out, &[DSA_IDX_HEAD_DIM, geom.idx_heads * rows]),
                (w_eff_out, &[64, rows]),
                (k_cache, &[DSA_IDX_HEAD_DIM, max_len]),
            ],
            scalars,
            rows_space(rows),
        )
    }
}

/// Lowers `dsa_idx_score` (signed ReLU-weighted reduction + causal mask + 32-bit unsigned `ukey`).
#[allow(clippy::too_many_arguments)]
pub fn lower_idx_score(
    geom: DsaGeometry,
    rows: u32,
    n_keys: u32,
    k_base: u32,
    coff: u32,
    raw_bf16: bool,
    raw: Span,
    w_eff: Span,
    k_scale: Option<Span>,
    cursor: Span,
    ukey_out: Span,
) -> Result<DsaStep> {
    if rows == 0 || n_keys == 0 || !n_keys.is_multiple_of(128) {
        return Err(format!(
            "dsa_idx_score requires rows >= 1 and n_keys ({n_keys}) positive multiple of 128"
        )
        .into());
    }
    let blk_keys = if n_keys >= 24 * 512 {
        512
    } else if n_keys >= 24 * 256 {
        256
    } else {
        128
    };
    let n_blks = n_keys.div_ceil(blk_keys);
    let sp = grid_2d(n_blks, rows);
    let scalars = vec![k_base, coff, blk_keys];
    if geom.is_fp8_indexer() {
        let ks = k_scale.ok_or("dsa_idx_score FP8 indexer requires k_scale slice")?;
        let kern = if raw_bf16 {
            &DSA_IDX_SCORE_RAW16
        } else {
            &DSA_IDX_SCORE_FP8
        };
        launch(
            kern,
            &[
                (raw, &[n_keys, geom.idx_heads, rows]),
                (w_eff, &[64, rows]),
                (ks, &[n_keys]),
                (cursor, &[1]),
                (ukey_out, &[n_keys, rows]),
            ],
            scalars,
            sp,
        )
    } else {
        if raw_bf16 {
            return Err("dsa_idx_score BF16 indexer uses F32 raw scores".into());
        }
        launch(
            &DSA_IDX_SCORE_BF16,
            &[
                (raw, &[n_keys, geom.idx_heads, rows]),
                (w_eff, &[64, rows]),
                (cursor, &[1]),
                (ukey_out, &[n_keys, rows]),
            ],
            scalars,
            sp,
        )
    }
}

/// Lowers `dsa_idx_select` (exact 32-bit unsigned bit-plane top-K in 80 KiB VLM).
/// `mode`: `0` = single-stage, `1` = Stage-1 chunks, `2` = Stage-2 merge.
#[allow(clippy::too_many_arguments)]
pub fn lower_idx_select(
    topk: u32,
    rows: u32,
    n_cand: u32,
    n_chunks: u32,
    coff: u32,
    chunk_off: u32,
    chunk_len: u32,
    mode: u32,
    ukey: Span,
    cursor: Span,
    bm: Span,
) -> Result<DsaStep> {
    if rows == 0
        || n_cand == 0
        || n_cand > DSA_SINGLE_STAGE_MAX
        || !n_cand.is_multiple_of(128)
        || n_chunks == 0
        || mode > 2
    {
        return Err(format!(
            "dsa_idx_select invalid params rows={rows} n_cand={n_cand} n_chunks={n_chunks} mode={mode}"
        )
        .into());
    }
    let ng = bitmap_groups(n_cand);
    launch(
        &DSA_IDX_SELECT,
        &[
            (ukey, &[n_cand, n_chunks, rows]),
            (cursor, &[1]),
            (bm, &[64, ng, n_chunks, rows]),
        ],
        vec![topk, coff, chunk_off, chunk_len, mode],
        grid_2d(n_chunks, rows),
    )
}

/// Lowers `dsa_idx_pack0` (single-stage bitmap -> ascending `out_pos {topk, T}`).
pub fn lower_idx_pack0(
    topk: u32,
    rows: u32,
    ng: u32,
    coff: u32,
    ns: u32,
    bm: Span,
    cursor: Span,
    out_pos: Span,
) -> Result<DsaStep> {
    // TODO(rusty-bends-overhaul): topk is a nonzero multiple of 64 so vectorized pack slice bounds [r0, r1) partition [0, topk) in aligned 64-element vectors without overlap or OOB stores.
    if topk == 0 || !topk.is_multiple_of(64) || rows == 0 || ng == 0 || ns == 0 {
        return Err("dsa_idx_pack0 invalid dimensions".into());
    }
    launch(
        &DSA_IDX_PACK0,
        &[(bm, &[64, ng, 1, rows]), (cursor, &[1]), (out_pos, &[topk, rows])],
        vec![topk, coff, ns],
        grid_2d(rows, ns),
    )
}

/// Lowers `dsa_idx_pack1` (Stage-1 chunk bitmap + ukey -> `(cand_ukey, cand_pos)`).
/// `ukey_len` is the actual tensor dim0 (`<= chunk_stride`), while `chunk_stride` is the fixed
/// Stage-1 chunk stride (`DSA_STAGE1_CHUNK = 32_768`) used for `orig_base = (chunk_off + ch) * chunk_stride`.
#[allow(clippy::too_many_arguments)]
pub fn lower_idx_pack1(
    topk: u32,
    rows: u32,
    ng: u32,
    n_chunks_batch: u32,
    n_chunks_total: u32,
    coff: u32,
    chunk_off: u32,
    ukey_len: u32,
    chunk_stride: u32,
    ns: u32,
    bm: Span,
    ukey: Span,
    cursor: Span,
    cand_ukey: Span,
    cand_pos: Span,
) -> Result<DsaStep> {
    // TODO(rusty-bends-overhaul): topk is a nonzero multiple of 64 so vectorized pack1 slice bounds [r0, r1) partition [0, topk) in aligned 64-element vectors without overlap or OOB stores.
    if topk == 0
        || !topk.is_multiple_of(64)
        || rows == 0
        || ng == 0
        || n_chunks_batch == 0
        || chunk_off + n_chunks_batch > n_chunks_total
        || ukey_len == 0
        || ukey_len > chunk_stride
        || ns == 0
    {
        return Err("dsa_idx_pack1 invalid chunk parameters".into());
    }
    launch(
        &DSA_IDX_PACK1,
        &[
            (bm, &[64, ng, n_chunks_batch, rows]),
            (ukey, &[ukey_len, n_chunks_batch, rows]),
            (cursor, &[1]),
            (cand_ukey, &[topk, n_chunks_total, rows]),
            (cand_pos, &[topk, n_chunks_total, rows]),
        ],
        vec![topk, coff, chunk_off, chunk_stride, ns],
        grid_2d(n_chunks_batch * ns, rows),
    )
}

/// Lowers `dsa_idx_pack2` (Stage-2 merge bitmap + `cand_pos` -> final ascending `out_pos {topk, T}`).
#[allow(clippy::too_many_arguments)]
pub fn lower_idx_pack2(
    topk: u32,
    rows: u32,
    ng: u32,
    n_cand: u32,
    coff: u32,
    ns: u32,
    bm: Span,
    cand_pos: Span,
    cursor: Span,
    out_pos: Span,
) -> Result<DsaStep> {
    // TODO(rusty-bends-overhaul): topk is a nonzero multiple of 64 so vectorized pack2 slice bounds [r0, r1) partition [0, topk) in aligned 64-element vectors without overlap or OOB stores.
    if topk == 0 || !topk.is_multiple_of(64) || rows == 0 || ng == 0 || n_cand == 0 || ns == 0 {
        return Err("dsa_idx_pack2 invalid dimensions".into());
    }
    launch(
        &DSA_IDX_PACK2,
        &[
            (bm, &[64, ng, 1, rows]),
            (cand_pos, &[n_cand, rows]),
            (cursor, &[1]),
            (out_pos, &[topk, rows]),
        ],
        vec![topk, coff, ns],
        grid_2d(rows, ns),
    )
}

/// Lowers `dsa_kv_write` (FP8 or BF16 KV cache update at `cursor + coff + t`).
#[allow(clippy::too_many_arguments)]
pub fn lower_kv_write(
    geom: DsaGeometry,
    rows: u32,
    max_len: u32,
    coff: u32,
    k_in: Span,
    v_in: Span,
    cursor: Span,
    k_cache: Span,
    v_cache: Span,
    kv_scale: Option<Span>,
) -> Result<DsaStep> {
    if rows == 0 || max_len == 0 {
        return Err("dsa_kv_write invalid rows or max_len".into());
    }
    if geom.is_fp8_kv() {
        let sc = kv_scale.ok_or("dsa_kv_write FP8 KV requires kv_scale span")?;
        launch(
            &DSA_KV_WRITE_FP8,
            &[
                (k_in, &[DSA_HEAD_DIM, rows]),
                (v_in, &[DSA_HEAD_DIM, rows]),
                (cursor, &[1]),
                (k_cache, &[DSA_HEAD_DIM, max_len]),
                (v_cache, &[DSA_HEAD_DIM, max_len]),
                (sc, &[4, max_len]),
            ],
            vec![coff],
            rows_space(rows),
        )
    } else {
        launch(
            &DSA_KV_WRITE_BF16,
            &[
                (k_in, &[DSA_HEAD_DIM, rows]),
                (v_in, &[DSA_HEAD_DIM, rows]),
                (cursor, &[1]),
                (k_cache, &[DSA_HEAD_DIM, max_len]),
                (v_cache, &[DSA_HEAD_DIM, max_len]),
            ],
            vec![coff],
            rows_space(rows),
        )
    }
}

/// Lowers `dsa_gather` (FP8 with in-kernel power-of-two dequant, or BF16) -> `kg` + VPERM'd `vg`.
#[allow(clippy::too_many_arguments)]
pub fn lower_gather(
    geom: DsaGeometry,
    rows: u32,
    max_len: u32,
    ns: u32,
    k_cache: Span,
    v_cache: Span,
    kv_scale: Option<Span>,
    out_pos: Span,
    kg: Span,
    vg: Span,
) -> Result<DsaStep> {
    if rows == 0 || max_len == 0 || ns == 0 {
        return Err("dsa_gather invalid parameters".into());
    }
    if geom.is_fp8_kv() {
        let sc = kv_scale.ok_or("dsa_gather FP8 KV requires kv_scale span")?;
        launch(
            &DSA_GATHER_FP8,
            &[
                (k_cache, &[DSA_HEAD_DIM, max_len]),
                (v_cache, &[DSA_HEAD_DIM, max_len]),
                (sc, &[4, max_len]),
                (out_pos, &[geom.topk, rows]),
                (kg, &[DSA_HEAD_DIM, geom.topk, rows]),
                (vg, &[DSA_HEAD_DIM, geom.topk, rows]),
            ],
            vec![ns],
            grid_2d(rows, ns),
        )
    } else {
        launch(
            &DSA_GATHER_BF16,
            &[
                (k_cache, &[DSA_HEAD_DIM, max_len]),
                (v_cache, &[DSA_HEAD_DIM, max_len]),
                (out_pos, &[geom.topk, rows]),
                (kg, &[DSA_HEAD_DIM, geom.topk, rows]),
                (vg, &[DSA_HEAD_DIM, geom.topk, rows]),
            ],
            vec![ns],
            grid_2d(rows, ns),
        )
    }
}

/// Lowers `dsa_softmax` over `topk` gathered slots -> interleaved BF16 `P` + `stats`.
pub fn lower_softmax(
    geom: DsaGeometry,
    rows: u32,
    coff: u32,
    scores: Span,
    cursor: Span,
    p: Span,
    stats: Span,
) -> Result<DsaStep> {
    if rows == 0 {
        return Err("dsa_softmax requires rows >= 1".into());
    }
    launch(
        &DSA_SOFTMAX,
        &[
            (scores, &[geom.topk, geom.q_heads, rows]),
            (cursor, &[1]),
            (p, &[geom.topk, geom.q_heads, rows]),
            (stats, &[64, 2, geom.q_heads, rows]),
        ],
        vec![coff, geom.attn_scale.to_bits()],
        rows_space(geom.q_heads * rows),
    )
}

/// Lowers `dsa_out`: normalizes `ao_part` by `stats` into linear BF16 `{256 * H_q, T}`.
pub fn lower_out(
    geom: DsaGeometry,
    rows: u32,
    ao_part: Span,
    stats: Span,
    ao: Span,
) -> Result<DsaStep> {
    if rows == 0 {
        return Err("dsa_out requires rows >= 1".into());
    }
    launch(
        &DSA_OUT,
        &[
            (ao_part, &[DSA_HEAD_DIM, geom.q_heads, rows]),
            (stats, &[64, 2, geom.q_heads, rows]),
            (ao, &[DSA_HEAD_DIM * geom.q_heads, rows]),
        ],
        vec![],
        rows_space(geom.q_heads * rows),
    )
}

/// Lowers `dsa_softmax_linear`: exact causal softmax over `k_len <= topk` contiguous keys ->
/// LINEAR BF16 `P {k_len, H_q, T}` (directly paired with contiguous linear V) + `stats`.
#[allow(clippy::too_many_arguments)]
pub fn lower_softmax_linear(
    geom: DsaGeometry,
    rows: u32,
    k_len: u32,
    coff: u32,
    scores: Span,
    cursor: Span,
    p: Span,
    stats: Span,
) -> Result<DsaStep> {
    if rows == 0 || k_len == 0 || k_len > geom.topk || !k_len.is_multiple_of(128) {
        return Err(format!("dsa_softmax_linear invalid rows={rows} k_len={k_len}").into());
    }
    launch(
        &DSA_SOFTMAX_LINEAR,
        &[
            (scores, &[k_len, geom.q_heads, rows]),
            (cursor, &[1]),
            (p, &[k_len, geom.q_heads, rows]),
            (stats, &[64, 2, geom.q_heads, rows]),
        ],
        vec![coff, geom.attn_scale.to_bits()],
        rows_space(geom.q_heads * rows),
    )
}

/// Lowers `dsa_kv_unpack_bf16`: single-pass dequant of contiguous FP8 KV `[0, k_len)` into
/// linear BF16 `k_dense`/`v_dense {256, k_len}` (zeroing unwritten slots `>= cursor + coff + rows`).
#[allow(clippy::too_many_arguments)]
pub fn lower_kv_unpack_bf16(
    geom: DsaGeometry,
    rows: u32,
    k_len: u32,
    max_len: u32,
    coff: u32,
    k_cache: Span,
    v_cache: Span,
    kv_scale: Span,
    cursor: Span,
    k_dense: Span,
    v_dense: Span,
) -> Result<DsaStep> {
    if !geom.is_fp8_kv() {
        return Err("dsa_kv_unpack_bf16 requires FP8 KV cache".into());
    }
    if rows == 0
        || k_len == 0
        || k_len > max_len
        || k_len > DSA_CONTIG_KV_MAX_KEYS
        || !k_len.is_multiple_of(128)
    {
        return Err(
            format!("dsa_kv_unpack_bf16 invalid rows={rows} k_len={k_len} max_len={max_len}")
                .into(),
        );
    }
    launch(
        &DSA_KV_UNPACK_BF16,
        &[
            (k_cache, &[DSA_HEAD_DIM, max_len]),
            (v_cache, &[DSA_HEAD_DIM, max_len]),
            (kv_scale, &[4, max_len]),
            (cursor, &[1]),
            (k_dense, &[DSA_HEAD_DIM, k_len]),
            (v_dense, &[DSA_HEAD_DIM, k_len]),
        ],
        vec![coff, rows],
        rows_space(k_len),
    )
}

/// Lowers `dsa_kv_zero_tail_bf16`: zeroes unwritten future BF16 KV tail slots
/// `[cursor + coff + rows, k_len)` in-place so dense PV MME never sees uninitialized HBM NaNs/Infs.
/// Performs 0 HBM stores when `cursor + coff + rows >= k_len`.
#[allow(clippy::too_many_arguments)]
pub fn lower_kv_zero_tail_bf16(
    geom: DsaGeometry,
    rows: u32,
    k_len: u32,
    max_len: u32,
    coff: u32,
    cursor: Span,
    k_cache: Span,
    v_cache: Span,
) -> Result<DsaStep> {
    if geom.is_fp8_kv() {
        return Err("dsa_kv_zero_tail_bf16 requires BF16 KV cache".into());
    }
    if rows == 0
        || k_len == 0
        || k_len > max_len
        || k_len > DSA_CONTIG_KV_MAX_KEYS
        || !k_len.is_multiple_of(128)
    {
        return Err(
            format!("dsa_kv_zero_tail_bf16 invalid rows={rows} k_len={k_len} max_len={max_len}")
                .into(),
        );
    }
    launch(
        &DSA_KV_ZERO_TAIL_BF16,
        &[
            (cursor, &[1]),
            (k_cache, &[DSA_HEAD_DIM, max_len]),
            (v_cache, &[DSA_HEAD_DIM, max_len]),
        ],
        vec![coff, rows],
        rows_space(k_len),
    )
}

/// Lowers `dsa_q_quant_fp8`: per-`(h, t)` dynamic UE8M0 quantization of BF16 `Q {256, H_q * T}`
/// into native-packed FP8 `q_fp8 {256, H_q * T}` + `q_scale f32 {64, H_q * T}`.
pub fn lower_q_quant_fp8(
    geom: DsaGeometry,
    rows: u32,
    q_bf16: Span,
    q_fp8: Span,
    q_scale: Span,
) -> Result<DsaStep> {
    if rows == 0 {
        return Err("dsa_q_quant_fp8 requires rows >= 1".into());
    }
    let m = geom.q_heads * rows;
    launch(
        &DSA_Q_QUANT_FP8,
        &[
            (q_bf16, &[DSA_HEAD_DIM, m]),
            (q_fp8, &[DSA_HEAD_DIM, m]),
            (q_scale, &[64, m]),
        ],
        vec![],
        rows_space(m),
    )
}

/// Lowers `dsa_gather_fp8_mme`: gathers `topk` selected FP8 KV rows keeping FP8 storage
/// (`kg_fp8` native-packed paired with `dsa_q_quant_fp8`, `vg_fp8` linear paired with `dsa_out`)
/// + per-slot scales `ks_g`, `vs_g f32 {topk, T}`.
#[allow(clippy::too_many_arguments)]
pub fn lower_gather_fp8_mme(
    geom: DsaGeometry,
    rows: u32,
    max_len: u32,
    ns: u32,
    k_cache: Span,
    v_cache: Span,
    kv_scale: Span,
    out_pos: Span,
    kg_fp8: Span,
    vg_fp8: Span,
    ks_g: Span,
    vs_g: Span,
) -> Result<DsaStep> {
    if !geom.is_fp8_kv() {
        return Err("dsa_gather_fp8_mme requires FP8 KV cache".into());
    }
    if rows == 0 || max_len == 0 || ns == 0 {
        return Err("dsa_gather_fp8_mme invalid parameters".into());
    }
    launch(
        &DSA_GATHER_FP8_MME,
        &[
            (k_cache, &[DSA_HEAD_DIM, max_len]),
            (v_cache, &[DSA_HEAD_DIM, max_len]),
            (kv_scale, &[4, max_len]),
            (out_pos, &[geom.topk, rows]),
            (kg_fp8, &[DSA_HEAD_DIM, geom.topk, rows]),
            (vg_fp8, &[DSA_HEAD_DIM, geom.topk, rows]),
            (ks_g, &[geom.topk, rows]),
            (vs_g, &[geom.topk, rows]),
        ],
        vec![ns],
        grid_2d(rows, ns),
    )
}

/// Lowers `dsa_kv_repack_fp8`: single-pass contiguous FP8 KV repack `[0, k_len)` for combined
/// dense short-context + FP8 MME attention (`ks_dense`/`vs_dense {k_len, 1}`, tail zeroed).
#[allow(clippy::too_many_arguments)]
pub fn lower_kv_repack_fp8(
    geom: DsaGeometry,
    rows: u32,
    k_len: u32,
    max_len: u32,
    coff: u32,
    k_cache: Span,
    v_cache: Span,
    kv_scale: Span,
    cursor: Span,
    k_dense_fp8: Span,
    v_dense_fp8: Span,
    ks_dense: Span,
    vs_dense: Span,
) -> Result<DsaStep> {
    if !geom.is_fp8_kv() {
        return Err("dsa_kv_repack_fp8 requires FP8 KV cache".into());
    }
    if rows == 0
        || k_len == 0
        || k_len > max_len
        || k_len > DSA_CONTIG_KV_MAX_KEYS
        || !k_len.is_multiple_of(128)
    {
        return Err(
            format!("dsa_kv_repack_fp8 invalid rows={rows} k_len={k_len} max_len={max_len}").into(),
        );
    }
    launch(
        &DSA_KV_REPACK_FP8,
        &[
            (k_cache, &[DSA_HEAD_DIM, max_len]),
            (v_cache, &[DSA_HEAD_DIM, max_len]),
            (kv_scale, &[4, max_len]),
            (cursor, &[1]),
            (k_dense_fp8, &[DSA_HEAD_DIM, k_len]),
            (v_dense_fp8, &[DSA_HEAD_DIM, k_len]),
            (ks_dense, &[k_len, 1]),
            (vs_dense, &[k_len, 1]),
        ],
        vec![coff, rows],
        rows_space(k_len / 64),
    )
}

/// Lowers `dsa_softmax_fp8`: restores FP8 Q/K scales, computes exact causal softmax, folds `vs_g`
/// into linear FP8 `P_fp8`, and writes `stats[:, 1] = s / p_scale` for untouched `dsa_out`.
/// Set `shared_kv_scales = true` for dense short (`ks_g`/`vs_g` `{k_len, 1}`), `false` for sparse (`{k_len, T}`).
#[allow(clippy::too_many_arguments)]
pub fn lower_softmax_fp8(
    geom: DsaGeometry,
    rows: u32,
    k_len: u32,
    coff: u32,
    shared_kv_scales: bool,
    scores: Span,
    cursor: Span,
    q_scale: Span,
    ks_g: Span,
    vs_g: Span,
    p_fp8: Span,
    stats: Span,
) -> Result<DsaStep> {
    if rows == 0 || k_len == 0 || k_len > geom.topk || !k_len.is_multiple_of(128) {
        return Err(format!("dsa_softmax_fp8 invalid rows={rows} k_len={k_len}").into());
    }
    let ks_rows = if shared_kv_scales { 1 } else { rows };
    launch(
        &DSA_SOFTMAX_FP8,
        &[
            (scores, &[k_len, geom.q_heads, rows]),
            (cursor, &[1]),
            (q_scale, &[64, geom.q_heads, rows]),
            (ks_g, &[k_len, ks_rows]),
            (vs_g, &[k_len, ks_rows]),
            (p_fp8, &[k_len, geom.q_heads, rows]),
            (stats, &[64, 2, geom.q_heads, rows]),
        ],
        vec![coff, geom.attn_scale.to_bits()],
        rows_space(geom.q_heads * rows),
    )
}

/// Balanced `HS` head-slice count for `dsa_softmax_masked_{bf16,fp8}` across Gaudi 2's 24 TPC cores.
/// Both BF16 (`k_len % 128 == 0` -> 256B row stride) and FP8 (`k_len % 256 == 0` -> 256B row stride)
/// start every head on an exact 256B boundary, so every TPC core's head slice is 256B-disjoint.
// TODO(rusty-bends-overhaul): prove `1 <= balanced_masked_softmax_hs(rows, q_heads, k_len, fp8) <= q_heads`,
// `(hs - 1) * q_heads.div_ceil(hs) < q_heads` (no empty head slices), and every head row starts
// on a 256B boundary (`k_len * elem_bytes % 256 == 0`), guaranteeing 256B cacheline disjointness
// across TPC cores with `partialStore == 0`.
pub const fn balanced_masked_softmax_hs(
    rows: u32,
    q_heads: u32,
    _k_len: u32,
    _fp8: bool,
) -> u32 {
    if rows == 0 || q_heads <= 1 {
        return 1;
    }
    let want = if rows >= CORES {
        1
    } else {
        let w = CORES.div_ceil(rows);
        if w > q_heads { q_heads } else { w }
    };
    let h_per_s = q_heads.div_ceil(want);
    let hs = q_heads.div_ceil(h_per_s);
    if hs == 0 { 1 } else { hs }
}

/// Lowers `dsa_softmax_masked_bf16`: exact top-`topk` binary-masked softmax over contiguous
/// `scores f32 {k_len, H_q, rows}` (`k_len <= 8,192`) -> linear BF16 `P` + exact `ESUM` `stats`.
#[allow(clippy::too_many_arguments)]
pub fn lower_softmax_masked_bf16(
    geom: DsaGeometry,
    rows: u32,
    k_len: u32,
    coff: u32,
    scores: Span,
    cursor: Span,
    out_pos: Span,
    p: Span,
    stats: Span,
) -> Result<DsaStep> {
    if rows == 0
        || k_len == 0
        || k_len > DSA_CONTIG_KV_MAX_KEYS
        || !k_len.is_multiple_of(128)
    {
        return Err(
            format!("dsa_softmax_masked_bf16 invalid rows={rows} k_len={k_len}").into(),
        );
    }
    let hs = balanced_masked_softmax_hs(rows, geom.q_heads, k_len, false);
    launch(
        &DSA_SOFTMAX_MASKED_BF16,
        &[
            (scores, &[k_len, geom.q_heads, rows]),
            (cursor, &[1]),
            (out_pos, &[geom.topk, rows]),
            (p, &[k_len, geom.q_heads, rows]),
            (stats, &[64, 2, geom.q_heads, rows]),
        ],
        vec![coff, geom.attn_scale.to_bits(), hs],
        grid_2d(rows, hs),
    )
}

/// Lowers `dsa_softmax_masked_fp8`: exact top-`topk` binary-masked FP8-MME softmax over contiguous
/// `scores f32 {k_len, H_q, rows}` (`k_len <= 8,192`) + shared `ks_dense`/`vs_dense {k_len, 1}` ->
/// linear FP8 `P_fp8` + `stats[:, 1] = s / p_scale` for untouched `dsa_out`.
#[allow(clippy::too_many_arguments)]
pub fn lower_softmax_masked_fp8(
    geom: DsaGeometry,
    rows: u32,
    k_len: u32,
    coff: u32,
    scores: Span,
    cursor: Span,
    out_pos: Span,
    q_scale: Span,
    ks_dense: Span,
    vs_dense: Span,
    p_fp8: Span,
    stats: Span,
) -> Result<DsaStep> {
    if rows == 0
        || k_len == 0
        || k_len > DSA_CONTIG_KV_MAX_KEYS
        || !k_len.is_multiple_of(256)
    {
        return Err(
            format!("dsa_softmax_masked_fp8 invalid rows={rows} k_len={k_len} (requires multiple of 256 <= {DSA_CONTIG_KV_MAX_KEYS})").into(),
        );
    }
    let hs = balanced_masked_softmax_hs(rows, geom.q_heads, k_len, true);
    launch(
        &DSA_SOFTMAX_MASKED_FP8,
        &[
            (scores, &[k_len, geom.q_heads, rows]),
            (cursor, &[1]),
            (out_pos, &[geom.topk, rows]),
            (q_scale, &[64, geom.q_heads, rows]),
            (ks_dense, &[k_len, 1]),
            (vs_dense, &[k_len, 1]),
            (p_fp8, &[k_len, geom.q_heads, rows]),
            (stats, &[64, 2, geom.q_heads, rows]),
        ],
        vec![coff, geom.attn_scale.to_bits(), hs],
        grid_2d(rows, hs),
    )
}
