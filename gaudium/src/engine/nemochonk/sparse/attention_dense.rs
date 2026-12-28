//! Opt-in dense short-context bypass (`GAUDIUM_NEMO_DSA_DENSE_SHORT=1`) for `active_keys <= topk`.
//!
//! When `ctx_bucket <= topk` (`<= 2,048` keys, e.g., 1K/2K prompts and the first two `1,024`-row
//! tiles of every prompt), every query token `t` attends strictly to the contiguous causal prefix
//! `[0 .. min(cursor + coff + t + 1, active_keys))` of the shared single-head KV cache. Instead of
//! running `dsa_gather` (`T * 2,048` rows = `2.0 GiB` HBM traffic per layer at `T = 1,024`) and
//! `2 * T` (`2,048`) per-token MME GEMMs, this module runs:
//!
//! - **BF16 KV (`!geom.is_fp8_kv()`):** ZERO gather / ZERO KV copy — batched looped
//!   `Fp32Gemm::new` QK directly on `k_cache[0..active_keys]` -> `dsa_softmax_linear` -> batched
//!   looped `Fp32Gemm::new` PV directly on `v_cache[0..active_keys]` -> untouched `dsa_out`.
//! - **FP8 KV, BF16 MME (`geom.is_fp8_kv() && !fp8_mme`):** single-pass `dsa_kv_unpack_bf16` once
//!   for the entire tile (`<= 2,048` rows = `<= 2 MiB`, `1,024x` less than sparse gather!) ->
//!   batched BF16 MME QK -> `dsa_softmax_linear` -> batched BF16 MME PV -> untouched `dsa_out`.
//! - **FP8 KV, FP8 MME (`geom.use_fp8_mme(wave_rows)`):** single-pass `dsa_kv_repack_fp8` once
//!   for the entire tile (`<= 1 MiB`) + `dsa_q_quant_fp8` -> batched `Fp32Gemm::fp8_143` QK ->
//!   `dsa_softmax_fp8(shared_kv_scales=true)` -> batched `Fp32Gemm::fp8_143` PV -> untouched `dsa_out`.
//!
//! At `T = 1,024` Flash (`4` waves of `256`, `M = 8,192`), total MME launches drop from `2,048`
//! to **`8`** (`256x` fewer launches), while scratch drops from `209 MiB` to **`97–110 MiB`**.

use super::{DSA_HEAD_DIM, GAUDI2_FP8_BIAS};
use super::geometry::{DsaGeometry, DsaLayerCache, DsaStep};
use super::steps::{
    lower_kv_repack_fp8, lower_kv_unpack_bf16, lower_kv_write, lower_kv_zero_tail_bf16, lower_out,
    lower_q_quant_fp8, lower_softmax_fp8, lower_softmax_linear,
};
use crate::engine::direct_graph::Result;
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::Operation;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Fp8Matrix};

/// Single-assignment HBM scratch layout for [`lower_dense_short_attention`].
///
/// Every tensor inside one wave is written at most once (zero intra-wave bank reuse required).
/// Optional `k_dense`/`v_dense` (and `ks_dense`/`vs_dense` in FP8 MME mode) are populated once in
/// wave 0 and read across all subsequent waves of the same tile.
#[derive(Debug, Clone, Copy)]
pub struct DsaDenseShortWork {
    pub active_keys: u32,
    pub wave_rows: u32,
    pub fp8_mme: bool,
    /// Unpacked/repacked contiguous keys `{256, active_keys}` (`Some` iff `geom.is_fp8_kv()`).
    pub k_dense: Option<Span>,
    /// Unpacked/repacked contiguous values `{256, active_keys}` (`Some` iff `geom.is_fp8_kv()`).
    pub v_dense: Option<Span>,
    /// Shared per-key F32 K scales `{active_keys, 1}` (`Some` iff `fp8_mme`).
    pub ks_dense: Option<Span>,
    /// Shared per-key F32 V scales `{active_keys, 1}` (`Some` iff `fp8_mme`).
    pub vs_dense: Option<Span>,
    /// Per-wave quantized FP8 queries `{256, H_q, wave_rows}` (`Some` iff `fp8_mme`).
    pub q_fp8: Option<Span>,
    /// Per-wave F32 query scales `{64, H_q, wave_rows}` (`Some` iff `fp8_mme`).
    pub q_scale: Option<Span>,
    /// Per-wave F32 attention scores `{active_keys, H_q, wave_rows}`.
    pub scores: Span,
    /// Per-wave linear softmax probs `{active_keys, H_q, wave_rows}` (BF16 or FP8 if `fp8_mme`).
    pub p: Span,
    /// Per-wave F32 softmax stats `{64, 2, H_q, wave_rows}`.
    pub stats: Span,
    /// Per-wave F32 PV partials `{256, H_q, wave_rows}`.
    pub ao_part: Span,
    pub used_bytes: u64,
}

impl DsaDenseShortWork {
    /// Exact 128-byte-aligned HBM scratch bytes required for dense short-context attention over
    /// `active_keys <= geom.topk` and waves of up to `wave_rows` query rows.
    // TODO(rusty-bends-overhaul): prove `bytes_needed(geom, active_keys, wave_rows) == used_bytes`
    // returned by `bind()`, every carved span is 128B-aligned, pairwise disjoint, inside scratch,
    // and strictly smaller than `DsaAttnTiledWork::bytes_needed(geom, 32, wave_rows)` at 256 rows.
    pub const fn bytes_needed(geom: DsaGeometry, active_keys: u32, wave_rows: u32) -> u64 {
        let k = active_keys as u64;
        let wq = wave_rows as u64;
        let hq = geom.q_heads as u64;
        let d = DSA_HEAD_DIM as u64;
        let fp8 = geom.use_fp8_mme(wave_rows);
        let p_el = if fp8 { 1u64 } else { 2u64 };

        let kv_tmp = if geom.is_fp8_kv() {
            let kv_el = if fp8 { 1u64 } else { 2u64 };
            let kv_pair = 2 * (d * k * kv_el).next_multiple_of(128);
            let kv_sc = if fp8 { 2 * (k * 4).next_multiple_of(128) } else { 0 };
            kv_pair + kv_sc
        } else {
            0
        };
        let q_tmp = if fp8 {
            (d * hq * wq).next_multiple_of(128) + (64 * hq * wq * 4).next_multiple_of(128)
        } else {
            0
        };
        let wave_core = (k * hq * wq * 4).next_multiple_of(128)
            + (k * hq * wq * p_el).next_multiple_of(128)
            + (64 * 2 * hq * wq * 4).next_multiple_of(128)
            + (d * hq * wq * 4).next_multiple_of(128);
        kv_tmp + q_tmp + wave_core
    }

    /// Carves all pairwise-disjoint 128B-aligned spans for dense short-context attention.
    pub fn bind(
        scratch: Span,
        geom: DsaGeometry,
        active_keys: u32,
        wave_rows: u32,
    ) -> Result<Self> {
        if active_keys == 0 || active_keys > geom.topk || !active_keys.is_multiple_of(128) {
            return Err(format!(
                "DsaDenseShortWork requires active_keys in 128..={} multiple of 128, got {active_keys}",
                geom.topk
            )
            .into());
        }
        if wave_rows == 0 {
            return Err("DsaDenseShortWork requires wave_rows >= 1".into());
        }
        let need = Self::bytes_needed(geom, active_keys, wave_rows);
        if scratch.bytes() < need {
            return Err(format!(
                "DsaDenseShortWork scratch too small: {} B < {need} B (active_keys={active_keys}, wave_rows={wave_rows})",
                scratch.bytes()
            )
            .into());
        }
        let fp8_mme = geom.use_fp8_mme(wave_rows);
        let p_el = if fp8_mme { 1u64 } else { 2u64 };
        let k = u64::from(active_keys);
        let wq = u64::from(wave_rows);
        let hq = u64::from(geom.q_heads);
        let d = u64::from(DSA_HEAD_DIM);

        let mut off = 0u64;
        let mut take = |bytes: u64| -> Result<Span> {
            let aligned = bytes.next_multiple_of(128);
            let sp = scratch.subspan(off, bytes)?;
            off += aligned;
            Ok(sp)
        };

        let (k_dense, v_dense, ks_dense, vs_dense) = if geom.is_fp8_kv() {
            let kv_el = if fp8_mme { 1u64 } else { 2u64 };
            let kd = take(d * k * kv_el)?;
            let vd = take(d * k * kv_el)?;
            let (ks, vs) = if fp8_mme {
                (Some(take(k * 4)?), Some(take(k * 4)?))
            } else {
                (None, None)
            };
            (Some(kd), Some(vd), ks, vs)
        } else {
            (None, None, None, None)
        };
        let (q_fp8, q_scale) = if fp8_mme {
            (Some(take(d * hq * wq)?), Some(take(64 * hq * wq * 4)?))
        } else {
            (None, None)
        };
        let scores = take(k * hq * wq * 4)?;
        let p = take(k * hq * wq * p_el)?;
        let stats = take(64 * 2 * hq * wq * 4)?;
        let ao_part = take(d * hq * wq * 4)?;

        Ok(Self {
            active_keys,
            wave_rows,
            fp8_mme,
            k_dense,
            v_dense,
            ks_dense,
            vs_dense,
            q_fp8,
            q_scale,
            scores,
            p,
            stats,
            ao_part,
            used_bytes: off,
        })
    }

    /// Dense short-context waves write every scratch tensor at most once (zero intra-wave reuse).
    pub fn reuse_spans(&self) -> Vec<Span> {
        Vec::new()
    }
}

/// Emits batched dense QK GEMMs `Q [M, 256] x K [k_len, 256]^T -> scores [M, k_len]` (F32),
/// preferring single-activation `with_row_loop()` (up to `M = 8,192`) and chunking cleanly for
/// arbitrary row counts or key widths.
// TODO(rusty-bends-overhaul): prove emitted MME GEMMs partition `[0, m_total)` disjointly and
// completely with zero out-of-bounds reads/writes on `q`, `k_mat`, and `scores`.
fn emit_dense_qk_gemms(
    m_total: u32,
    k_len: u32,
    fp8: bool,
    q: Span,
    k_mat: Span,
    scores: Span,
    steps: &mut Vec<DsaStep>,
) -> Result<()> {
    let q_el = if fp8 { 1u64 } else { 2u64 };
    let q_row_b = u64::from(DSA_HEAD_DIM) * q_el;
    let sc_row_b = u64::from(k_len) * 4;
    let mut m_off = 0u32;
    while m_off < m_total {
        let rem = m_total - m_off;
        // Try a single looped MME activation for 512-aligned tall waves up to 8,192 rows.
        let try_tall = if rem >= 1024 {
            let cand = rem.min(8192) & !511;
            if cand >= 1024 {
                let q_sub = q.subspan(u64::from(m_off) * q_row_b, u64::from(cand) * q_row_b)?;
                let sc_sub = scores.subspan(u64::from(m_off) * sc_row_b, u64::from(cand) * sc_row_b)?;
                let built = if fp8 {
                    Fp32Gemm::fp8_143(
                        cand,
                        DSA_HEAD_DIM,
                        k_len,
                        BLayout::Nk,
                        Fp8Matrix::new(q_sub.address(), q_sub.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
                        Fp8Matrix::new(k_mat.address(), k_mat.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
                        Fp32Matrix::new(sc_sub.address(), sc_sub.bytes(), k_len),
                    )
                } else {
                    Fp32Gemm::new(
                        cand,
                        DSA_HEAD_DIM,
                        k_len,
                        BLayout::Nk,
                        Bf16Matrix::new(q_sub.address(), q_sub.bytes(), DSA_HEAD_DIM),
                        Bf16Matrix::new(k_mat.address(), k_mat.bytes(), DSA_HEAD_DIM),
                        Fp32Matrix::new(sc_sub.address(), sc_sub.bytes(), k_len),
                    )
                };
                match built.ok().and_then(|g| g.with_row_loop()) {
                    Some(looped) => Some((cand, looped)),
                    None => None,
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some((cand, looped)) = try_tall {
            steps.push(DsaStep::Product(Operation::Fp32(looped)));
            m_off += cand;
            continue;
        }
        let chunk = rem.min(2048);
        let q_sub = q.subspan(u64::from(m_off) * q_row_b, u64::from(chunk) * q_row_b)?;
        let sc_sub = scores.subspan(u64::from(m_off) * sc_row_b, u64::from(chunk) * sc_row_b)?;
        let g = if fp8 {
            Fp32Gemm::fp8_143(
                chunk,
                DSA_HEAD_DIM,
                k_len,
                BLayout::Nk,
                Fp8Matrix::new(q_sub.address(), q_sub.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
                Fp8Matrix::new(k_mat.address(), k_mat.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
                Fp32Matrix::new(sc_sub.address(), sc_sub.bytes(), k_len),
            )?
        } else {
            Fp32Gemm::new(
                chunk,
                DSA_HEAD_DIM,
                k_len,
                BLayout::Nk,
                Bf16Matrix::new(q_sub.address(), q_sub.bytes(), DSA_HEAD_DIM),
                Bf16Matrix::new(k_mat.address(), k_mat.bytes(), DSA_HEAD_DIM),
                Fp32Matrix::new(sc_sub.address(), sc_sub.bytes(), k_len),
            )?
        };
        let g = g.with_row_block(512).unwrap_or(g);
        steps.push(DsaStep::Product(Operation::Fp32(g)));
        m_off += chunk;
    }
    Ok(())
}

/// Emits batched dense PV GEMMs `P [M, k_len] x V [k_len, 256] -> ao_part [M, 256]` (F32),
/// preferring single-activation `with_split_loop(true)` (holding `V` on-chip across the loop!).
// TODO(rusty-bends-overhaul): prove emitted MME GEMMs partition `[0, m_total)` disjointly and
// completely with zero out-of-bounds reads/writes on `p`, `v_mat`, and `ao_part`.
fn emit_dense_pv_gemms(
    m_total: u32,
    k_len: u32,
    fp8: bool,
    p: Span,
    v_mat: Span,
    ao_part: Span,
    steps: &mut Vec<DsaStep>,
) -> Result<()> {
    let p_el = if fp8 { 1u64 } else { 2u64 };
    let p_row_b = u64::from(k_len) * p_el;
    let ao_row_b = u64::from(DSA_HEAD_DIM) * 4;
    let mut m_off = 0u32;
    while m_off < m_total {
        let rem = m_total - m_off;
        let try_tall = if rem >= 1024 {
            let cand = rem.min(8192) & !511;
            if cand >= 1024 {
                let p_sub = p.subspan(u64::from(m_off) * p_row_b, u64::from(cand) * p_row_b)?;
                let ao_sub = ao_part.subspan(u64::from(m_off) * ao_row_b, u64::from(cand) * ao_row_b)?;
                let built = if fp8 {
                    Fp32Gemm::fp8_143(
                        cand,
                        k_len,
                        DSA_HEAD_DIM,
                        BLayout::Kn,
                        Fp8Matrix::new(p_sub.address(), p_sub.bytes(), k_len, GAUDI2_FP8_BIAS),
                        Fp8Matrix::new(v_mat.address(), v_mat.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
                        Fp32Matrix::new(ao_sub.address(), ao_sub.bytes(), DSA_HEAD_DIM),
                    )
                } else {
                    Fp32Gemm::new(
                        cand,
                        k_len,
                        DSA_HEAD_DIM,
                        BLayout::Kn,
                        Bf16Matrix::new(p_sub.address(), p_sub.bytes(), k_len),
                        Bf16Matrix::new(v_mat.address(), v_mat.bytes(), DSA_HEAD_DIM),
                        Fp32Matrix::new(ao_sub.address(), ao_sub.bytes(), DSA_HEAD_DIM),
                    )
                };
                match built.ok().and_then(|g| g.with_split_loop(true)) {
                    Some(looped) => Some((cand, looped)),
                    None => None,
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some((cand, looped)) = try_tall {
            steps.push(DsaStep::Product(Operation::Fp32(looped)));
            m_off += cand;
            continue;
        }
        let chunk = rem.min(2048);
        let p_sub = p.subspan(u64::from(m_off) * p_row_b, u64::from(chunk) * p_row_b)?;
        let ao_sub = ao_part.subspan(u64::from(m_off) * ao_row_b, u64::from(chunk) * ao_row_b)?;
        let g = if fp8 {
            Fp32Gemm::fp8_143(
                chunk,
                k_len,
                DSA_HEAD_DIM,
                BLayout::Kn,
                Fp8Matrix::new(p_sub.address(), p_sub.bytes(), k_len, GAUDI2_FP8_BIAS),
                Fp8Matrix::new(v_mat.address(), v_mat.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
                Fp32Matrix::new(ao_sub.address(), ao_sub.bytes(), DSA_HEAD_DIM),
            )?
        } else {
            Fp32Gemm::new(
                chunk,
                k_len,
                DSA_HEAD_DIM,
                BLayout::Kn,
                Bf16Matrix::new(p_sub.address(), p_sub.bytes(), k_len),
                Bf16Matrix::new(v_mat.address(), v_mat.bytes(), DSA_HEAD_DIM),
                Fp32Matrix::new(ao_sub.address(), ao_sub.bytes(), DSA_HEAD_DIM),
            )?
        };
        let g = g.with_split_rows().unwrap_or(g);
        steps.push(DsaStep::Product(Operation::Fp32(g)));
        m_off += chunk;
    }
    Ok(())
}

/// Lowers one wave (`wave_rows <= work.wave_rows`) of dense short-context attention starting at
/// query row `wave_q0`. When `emit_kv_write` is `true` (wave 0), writes all `total_kv_rows` into
/// the KV cache and (if FP8 KV) unpacks/repacks `[0, work.active_keys)` ONCE for all waves.
#[allow(clippy::too_many_arguments)]
pub fn lower_dense_short_attention_wave(
    geom: DsaGeometry,
    total_kv_rows: u32,
    wave_q0: u32,
    wave_rows: u32,
    emit_kv_write: bool,
    coff: u32,
    q: Span,
    k_in: Span,
    v_in: Span,
    cache: &DsaLayerCache,
    cursor: Span,
    work: &DsaDenseShortWork,
    ao: Span,
) -> Result<Vec<DsaStep>> {
    if wave_rows == 0 || wave_rows > work.wave_rows {
        return Err(format!(
            "lower_dense_short_attention_wave invalid wave_rows={wave_rows} (work.wave_rows={})",
            work.wave_rows
        )
        .into());
    }
    if work.active_keys > cache.max_len || work.active_keys > geom.topk {
        return Err(format!(
            "lower_dense_short_attention_wave active_keys={} exceeds max_len={} or topk={}",
            work.active_keys, cache.max_len, geom.topk
        )
        .into());
    }
    if work.fp8_mme && !geom.is_fp8_kv() {
        return Err("DsaDenseShortWork(fp8_mme=true) requires FP8 KV cache".into());
    }

    let k_len = work.active_keys;
    let fp8 = work.fp8_mme;
    let mut steps = Vec::with_capacity(12);

    if emit_kv_write {
        steps.push(lower_kv_write(
            geom,
            total_kv_rows,
            cache.max_len,
            coff,
            k_in,
            v_in,
            cursor,
            cache.k_cache,
            cache.v_cache,
            cache.kv_scale,
        )?);
        if geom.is_fp8_kv() {
            let kv_scale = cache
                .kv_scale
                .ok_or("dense short FP8 KV requires cache.kv_scale")?;
            let kd = work.k_dense.ok_or("DsaDenseShortWork missing k_dense")?;
            let vd = work.v_dense.ok_or("DsaDenseShortWork missing v_dense")?;
            if fp8 {
                let ksd = work.ks_dense.ok_or("DsaDenseShortWork missing ks_dense")?;
                let vsd = work.vs_dense.ok_or("DsaDenseShortWork missing vs_dense")?;
                steps.push(lower_kv_repack_fp8(
                    geom,
                    total_kv_rows,
                    k_len,
                    cache.max_len,
                    coff,
                    cache.k_cache,
                    cache.v_cache,
                    kv_scale,
                    cursor,
                    kd,
                    vd,
                    ksd,
                    vsd,
                )?);
            } else {
                steps.push(lower_kv_unpack_bf16(
                    geom,
                    total_kv_rows,
                    k_len,
                    cache.max_len,
                    coff,
                    cache.k_cache,
                    cache.v_cache,
                    kv_scale,
                    cursor,
                    kd,
                    vd,
                )?);
            }
        } else {
            // Zero unwritten future BF16 KV tail slots `[cursor + coff + total_kv_rows, k_len)`
            // in-place (0 HBM stores when full!) so dense PV never multiplies 0.0 * uninitialized NaN.
            steps.push(lower_kv_zero_tail_bf16(
                geom,
                total_kv_rows,
                k_len,
                cache.max_len,
                coff,
                cursor,
                cache.k_cache,
                cache.v_cache,
            )?);
        }
    }

    let q_tok_bytes = u64::from(geom.q_heads * DSA_HEAD_DIM) * 2;
    let q_fp8_tok_bytes = u64::from(geom.q_heads * DSA_HEAD_DIM);
    let q_sc_tok_bytes = u64::from(64 * geom.q_heads) * 4;
    let sc_tok_bytes = u64::from(geom.q_heads * k_len) * 4;
    let p_tok_bytes = u64::from(geom.q_heads * k_len) * if fp8 { 1 } else { 2 };
    let st_tok_bytes = u64::from(64 * 2 * geom.q_heads) * 4;
    let aop_tok_bytes = u64::from(geom.q_heads * DSA_HEAD_DIM) * 4;

    let gq0_u = u64::from(wave_q0);
    let wr_u = u64::from(wave_rows);
    let q_sub = q.subspan(gq0_u * q_tok_bytes, wr_u * q_tok_bytes)?;
    let ao_sub = ao.subspan(gq0_u * q_tok_bytes, wr_u * q_tok_bytes)?;
    let sc_sub = work.scores.subspan(0, wr_u * sc_tok_bytes)?;
    let p_sub = work.p.subspan(0, wr_u * p_tok_bytes)?;
    let st_sub = work.stats.subspan(0, wr_u * st_tok_bytes)?;
    let aop_sub = work.ao_part.subspan(0, wr_u * aop_tok_bytes)?;

    let (k_mat, v_mat) = if geom.is_fp8_kv() {
        (
            work.k_dense.ok_or("DsaDenseShortWork missing k_dense")?,
            work.v_dense.ok_or("DsaDenseShortWork missing v_dense")?,
        )
    } else {
        let kv_bytes = u64::from(k_len) * u64::from(DSA_HEAD_DIM) * 2;
        (
            cache.k_cache.subspan(0, kv_bytes)?,
            cache.v_cache.subspan(0, kv_bytes)?,
        )
    };

    let m_total = geom.q_heads * wave_rows;
    if fp8 {
        let qf_sub = work
            .q_fp8
            .ok_or("DsaDenseShortWork missing q_fp8")?
            .subspan(0, wr_u * q_fp8_tok_bytes)?;
        let qs_sub = work
            .q_scale
            .ok_or("DsaDenseShortWork missing q_scale")?
            .subspan(0, wr_u * q_sc_tok_bytes)?;
        let ksd = work.ks_dense.ok_or("DsaDenseShortWork missing ks_dense")?;
        let vsd = work.vs_dense.ok_or("DsaDenseShortWork missing vs_dense")?;

        steps.push(lower_q_quant_fp8(geom, wave_rows, q_sub, qf_sub, qs_sub)?);
        emit_dense_qk_gemms(m_total, k_len, true, qf_sub, k_mat, sc_sub, &mut steps)?;
        steps.push(lower_softmax_fp8(
            geom,
            wave_rows,
            k_len,
            coff + wave_q0,
            true,
            sc_sub,
            cursor,
            qs_sub,
            ksd,
            vsd,
            p_sub,
            st_sub,
        )?);
        emit_dense_pv_gemms(m_total, k_len, true, p_sub, v_mat, aop_sub, &mut steps)?;
        steps.push(lower_out(geom, wave_rows, aop_sub, st_sub, ao_sub)?);
    } else {
        emit_dense_qk_gemms(m_total, k_len, false, q_sub, k_mat, sc_sub, &mut steps)?;
        steps.push(lower_softmax_linear(
            geom,
            wave_rows,
            k_len,
            coff + wave_q0,
            sc_sub,
            cursor,
            p_sub,
            st_sub,
        )?);
        emit_dense_pv_gemms(m_total, k_len, false, p_sub, v_mat, aop_sub, &mut steps)?;
        steps.push(lower_out(geom, wave_rows, aop_sub, st_sub, ao_sub)?);
    }

    Ok(steps)
}

/// Lowers dense short-context attention (`active_keys <= geom.topk`) across one or more
/// `<= work.wave_rows` waves (`1` wave for `rows <= 256`, `4` waves for `rows = 1,024`).
#[allow(clippy::too_many_arguments)]
pub fn lower_dense_short_attention(
    geom: DsaGeometry,
    rows: u32,
    coff: u32,
    q: Span,
    k_in: Span,
    v_in: Span,
    cache: &DsaLayerCache,
    cursor: Span,
    work: &DsaDenseShortWork,
    ao: Span,
) -> Result<Vec<Vec<DsaStep>>> {
    if rows == 0 {
        return Err("lower_dense_short_attention requires rows >= 1".into());
    }
    let mut waves = Vec::with_capacity(rows.div_ceil(work.wave_rows) as usize);
    let mut wave_q0 = 0u32;
    while wave_q0 < rows {
        let wave_rows = (rows - wave_q0).min(work.wave_rows);
        waves.push(lower_dense_short_attention_wave(
            geom,
            rows,
            wave_q0,
            wave_rows,
            wave_q0 == 0,
            coff,
            q,
            k_in,
            v_in,
            cache,
            cursor,
            work,
            ao,
        )?);
        wave_q0 += wave_rows;
    }
    Ok(waves)
}
