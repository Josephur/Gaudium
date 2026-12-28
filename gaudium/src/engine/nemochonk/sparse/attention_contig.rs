//! Opt-in Exact-Mask Contiguous-KV DSA (`GAUDIUM_NEMO_DSA_CONTIG_KV=1`) for `2,048 < kv_len <= 8,192`.
//!
//! Eliminates `dsa_gather` (`20.57 ms` / `2.4 GB`/layer on Nano 8K) completely while keeping the
//! **exact top-2,048 selection** (`out_pos {topk, T}`) produced by the DSA indexer with **zero
//! quality approximation**:
//!
//! - **BF16 KV (`!geom.is_fp8_kv()`):** ZERO gather / ZERO KV copy — `dsa_kv_zero_tail_bf16`
//!   zeroes unwritten future tail `[cursor + coff + total_kv_rows, active_keys)` in-place ->
//!   contiguous batched MME QK directly on `k_cache[0..active_keys]` -> `dsa_softmax_masked_bf16`
//!   (exact top-2,048 binary mask in 1 KiB SLM + 32 KiB VLM, bit-identical `m`, `s`, and selected
//!   `P` to gathered `dsa_softmax`, exact `0.0` at every unselected/future key) -> contiguous
//!   batched MME PV directly on `v_cache[0..active_keys]` -> untouched `dsa_out`.
//! - **FP8 KV, BF16 MME (`geom.is_fp8_kv() && !fp8_mme`):** single-pass `dsa_kv_unpack_bf16` once
//!   for the entire tile (`<= 8,192` rows = `8 MiB`, amortized across all `T` query tokens) ->
//!   contiguous batched BF16 MME QK -> `dsa_softmax_masked_bf16` -> contiguous batched BF16 MME PV
//!   -> untouched `dsa_out`.
//! - **FP8 KV, FP8 MME (`geom.is_fp8_kv() && fp8_mme`):** single-pass `dsa_kv_repack_fp8` once
//!   for the entire tile (`<= 4.06 MiB`) + `dsa_q_quant_fp8` -> contiguous batched `Fp32Gemm::fp8_143`
//!   QK -> `dsa_softmax_masked_fp8` (bit-identical `m`, `s_eff`, and selected `P_fp8` to gathered
//!   `dsa_softmax_fp8`) -> contiguous batched `Fp32Gemm::fp8_143` PV -> untouched `dsa_out`.
//!
//! Each `DSA_ATTN_WAVE_Q` (`256`) wave sub-tiles across `sub_q = wave_rows.min(contig_sub_q_cap)`
//! (`64` for Nano and Flash `<= 4,096`; `32` for Flash `> 4,096` so every full sub-tile writes all
//! of `scores` in a single `panel_nk(1024)` op), keeping peak HBM scratch at `active_keys = 8,192`
//! to **46.1–57.5 MiB** on both Nano and Flash — `2.26x–4.22x` smaller than `DsaAttnTiledWork`
//! (`104.0–209.0 MiB`) while reducing `T = 1,024` MME launches from `2,048` to `32–64` (`32x–64x`
//! fewer launches).

use super::{
    DSA_CONTIG_KV_MAX_KEYS, DSA_CONTIG_KV_SUB_Q, DSA_FP8_MME_MIN_ROWS, DSA_HEAD_DIM,
    GAUDI2_FP8_BIAS,
};
use super::geometry::{DsaGeometry, DsaLayerCache, DsaStep};
use super::steps::{
    lower_kv_repack_fp8, lower_kv_unpack_bf16, lower_kv_write, lower_kv_zero_tail_bf16, lower_out,
    lower_q_quant_fp8, lower_softmax_masked_bf16, lower_softmax_masked_fp8,
};
use crate::engine::direct_dense;
use crate::engine::direct_graph::Result;
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::Operation;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Fp8Matrix, MAX_M};

/// HBM scratch layout for [`lower_contig_kv_attention`] and [`lower_contig_kv_attention_wave`].
///
/// Optional `k_dense`/`v_dense` (and `ks_dense`/`vs_dense` in FP8 MME mode) are populated once in
/// wave 0 and read across all waves of the tile. Per-sub-tile spans (`scores`, `p`, `stats`,
/// `ao_part`, plus `q_fp8`/`q_scale` when `fp8_mme`) are sized for
/// `sub_q = wave_rows.min(contig_sub_q_cap(geom, active_keys))` and reused across sub-tiles when
/// `wave_rows > sub_q` (returned by [`Self::reuse_spans`]).
#[derive(Debug, Clone, Copy)]
pub struct DsaContigKvWork {
    pub active_keys: u32,
    pub wave_rows: u32,
    pub sub_q: u32,
    pub fp8_mme: bool,
    /// Unpacked/repacked contiguous keys `{256, active_keys}` (`Some` iff `geom.is_fp8_kv()`).
    pub k_dense: Option<Span>,
    /// Unpacked/repacked contiguous values `{256, active_keys}` (`Some` iff `geom.is_fp8_kv()`).
    pub v_dense: Option<Span>,
    /// Shared per-key F32 K scales `{active_keys, 1}` (`Some` iff `fp8_mme`).
    pub ks_dense: Option<Span>,
    /// Shared per-key F32 V scales `{active_keys, 1}` (`Some` iff `fp8_mme`).
    pub vs_dense: Option<Span>,
    /// Per-sub-tile quantized FP8 queries `{256, H_q, sub_q}` (`Some` iff `fp8_mme`).
    pub q_fp8: Option<Span>,
    /// Per-sub-tile F32 query scales `{64, H_q, sub_q}` (`Some` iff `fp8_mme`).
    pub q_scale: Option<Span>,
    /// Per-sub-tile F32 attention scores `{active_keys, H_q, sub_q}`.
    pub scores: Span,
    /// Per-sub-tile linear masked softmax probs `{active_keys, H_q, sub_q}` (BF16 or FP8).
    pub p: Span,
    /// Per-sub-tile F32 softmax stats `{64, 2, H_q, sub_q}`.
    pub stats: Span,
    /// Per-sub-tile F32 PV partials `{256, H_q, sub_q}`.
    pub ao_part: Span,
    pub used_bytes: u64,
}

const fn contig_uses_fp8_mme(geom: DsaGeometry, wave_rows: u32) -> bool {
    geom.use_fp8_mme(wave_rows)
        || (wave_rows < DSA_FP8_MME_MIN_ROWS && geom.use_fp8_mme_decode(wave_rows))
}

/// Maximum query rows per sub-tile so every full sub-tile's QK and PV GEMMs each emit a SINGLE
/// MME operation covering the entire reused `scores` and `ao_part` spans (required by
/// `Dag::with_tiled_reuse`'s whole-span overwrite invariant):
/// - `active_keys <= 4,096`: single-op limit is `MAX_M` (`2,048` head-rows), capped at
///   `DSA_CONTIG_KV_SUB_Q` (`64`) -> `Nano (H_q=16): 64`, `Flash (H_q=32): 64`.
/// - `active_keys > 4,096`: single-op `panel_nk` limit is `1,024` head-rows -> `Nano: 64`,
///   `Flash: 32` (halving Flash 8K peak scratch from `99.0` to `49.5 MiB` BF16).
// TODO(rusty-bends-overhaul): prove `geom.q_heads * contig_sub_q_cap(geom, active_keys) <=
// if active_keys > 4096 { 1024 } else { MAX_M }`, so every full sub-tile writes all of `scores`
// and `ao_part` in one MME operation and strictly contains any earlier partial sub-tile view.
const fn contig_sub_q_cap(geom: DsaGeometry, active_keys: u32) -> u32 {
    let max_m_single = if active_keys > 4096 { 1024 } else { MAX_M };
    let by_heads = if geom.q_heads == 0 {
        1
    } else {
        max_m_single / geom.q_heads
    };
    let capped = if by_heads < DSA_CONTIG_KV_SUB_Q {
        by_heads
    } else {
        DSA_CONTIG_KV_SUB_Q
    };
    if capped == 0 { 1 } else { capped }
}

impl DsaContigKvWork {
    /// Exact 128-byte-aligned HBM scratch bytes required for Exact-Mask Contiguous-KV DSA over
    /// `active_keys <= DSA_CONTIG_KV_MAX_KEYS` (`8,192`) and waves of up to `wave_rows` query rows.
    // TODO(rusty-bends-overhaul): prove `bytes_needed(geom, active_keys, wave_rows) == used_bytes`
    // returned by `bind()`, every carved span is 128B-aligned, pairwise disjoint, inside scratch,
    // and at `active_keys = 8,192, wave_rows = 256`, `bytes_needed` is strictly less than
    // `DsaAttnTiledWork::bytes_needed(geom, 32, 256)` on both Nano (`H_q=16`) and Flash (`H_q=32`).
    pub const fn bytes_needed(geom: DsaGeometry, active_keys: u32, wave_rows: u32) -> u64 {
        let k = active_keys as u64;
        let cap = contig_sub_q_cap(geom, active_keys);
        let sq = if wave_rows < cap {
            wave_rows as u64
        } else {
            cap as u64
        };
        let hq = geom.q_heads as u64;
        let d = DSA_HEAD_DIM as u64;
        let fp8 = contig_uses_fp8_mme(geom, wave_rows);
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
            (d * hq * sq).next_multiple_of(128) + (64 * hq * sq * 4).next_multiple_of(128)
        } else {
            0
        };
        let sub_core = (k * hq * sq * 4).next_multiple_of(128)
            + (k * hq * sq * p_el).next_multiple_of(128)
            + (64 * 2 * hq * sq * 4).next_multiple_of(128)
            + (d * hq * sq * 4).next_multiple_of(128);
        kv_tmp + q_tmp + sub_core
    }

    /// Carves all pairwise-disjoint 128B-aligned spans for Exact-Mask Contiguous-KV DSA.
    pub fn bind(
        scratch: Span,
        geom: DsaGeometry,
        active_keys: u32,
        wave_rows: u32,
    ) -> Result<Self> {
        if wave_rows == 0 {
            return Err("DsaContigKvWork requires wave_rows >= 1".into());
        }
        let fp8_mme = contig_uses_fp8_mme(geom, wave_rows);
        let align = if fp8_mme { 256 } else { 128 };
        if active_keys == 0
            || active_keys > DSA_CONTIG_KV_MAX_KEYS
            || !active_keys.is_multiple_of(align)
        {
            return Err(format!(
                "DsaContigKvWork requires active_keys in {align}..={DSA_CONTIG_KV_MAX_KEYS} multiple of {align} (fp8_mme={fp8_mme}), got {active_keys}"
            )
            .into());
        }
        let need = Self::bytes_needed(geom, active_keys, wave_rows);
        if scratch.bytes() < need {
            return Err(format!(
                "DsaContigKvWork scratch too small: {} B < {need} B (active_keys={active_keys}, wave_rows={wave_rows})",
                scratch.bytes()
            )
            .into());
        }
        let sub_q = wave_rows.min(contig_sub_q_cap(geom, active_keys));
        let p_el = if fp8_mme { 1u64 } else { 2u64 };
        let k = u64::from(active_keys);
        let sq = u64::from(sub_q);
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
            (Some(take(d * hq * sq)?), Some(take(64 * hq * sq * 4)?))
        } else {
            (None, None)
        };
        let scores = take(k * hq * sq * 4)?;
        let p = take(k * hq * sq * p_el)?;
        let stats = take(64 * 2 * hq * sq * 4)?;
        let ao_part = take(d * hq * sq * 4)?;

        Ok(Self {
            active_keys,
            wave_rows,
            sub_q,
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

    /// Reused per-sub-tile spans inside one wave when `wave_rows > sub_q`; empty when single-shot.
    pub fn reuse_spans(&self) -> Vec<Span> {
        if self.wave_rows <= self.sub_q {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(6);
        if let Some(qf) = self.q_fp8 {
            out.push(qf);
        }
        if let Some(qs) = self.q_scale {
            out.push(qs);
        }
        out.push(self.scores);
        out.push(self.p);
        out.push(self.stats);
        out.push(self.ao_part);
        out
    }
}

/// Emits contiguous batched QK GEMMs `Q [M, 256] x K [k_len, 256]^T -> scores [M, k_len]` (F32)
/// across all `k_len <= 8,192`:
/// - `k_len <= 4,096`: prefers single-activation `with_row_loop()` / `with_row_block(512)`.
/// - `4,096 < k_len <= 8,192` and `M >= 256`: uses `bf16_panel_nk` / `fp8_143_panel_nk` on
///   `256..=1,024`-row panels (column walk `<= 8,192 == ROUTED_COLUMNS`, compatible with routed
///   compact-MME reports; `hold = true` for FP8 since `K = 256 <= 5,120`).
/// - Small/remainder rows: `Fp32Gemm::new` / `fp8_143` (with `with_row_block(512)` when accepted).
// TODO(rusty-bends-overhaul): prove emitted QK GEMMs partition `[0, m_total)` disjointly and
// completely with zero out-of-bounds reads/writes on `q`, `k_mat`, and `scores` for all
// `128 <= k_len <= 8,192` (multiple of 128) and `m_total >= 1`.
fn emit_contig_qk_gemms(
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
        // 1. Single-activation `with_row_loop()` for `k_len <= 4,096` and tall 512-aligned chunks
        // (never split a `<= MAX_M` single-op product into two GEMMs, preserving whole-span reuse).
        if k_len <= 4096 && rem >= 1024 && (rem > MAX_M || rem.is_multiple_of(512)) {
            let cand = rem.min(8192) & !511;
            if cand >= 1024 {
                let q_sub = q.subspan(u64::from(m_off) * q_row_b, u64::from(cand) * q_row_b)?;
                let sc_sub =
                    scores.subspan(u64::from(m_off) * sc_row_b, u64::from(cand) * sc_row_b)?;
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
                if let Some(looped) = built.ok().and_then(|g| g.with_row_loop()) {
                    steps.push(DsaStep::Product(Operation::Fp32(looped)));
                    m_off += cand;
                    continue;
                }
            }
        }
        // 2. Wide `4,096 < k_len <= 8,192` panel walk (`256..=1,024`-row HBM panels; never split
        // a `<= MAX_M` single-op product into two GEMMs, preserving whole-span reuse).
        if k_len > 4096 && rem >= 256 && (rem > MAX_M || (rem <= 1024 && rem.is_multiple_of(256))) {
            let cand = (rem / 256 * 256).min(1024);
            if direct_dense::panel(cand) {
                let q_sub = q.subspan(u64::from(m_off) * q_row_b, u64::from(cand) * q_row_b)?;
                let sc_sub =
                    scores.subspan(u64::from(m_off) * sc_row_b, u64::from(cand) * sc_row_b)?;
                let ph = if cand.is_multiple_of(512) { 512 } else { 256 };
                let cols = k_len.next_multiple_of(512).min(direct_dense::ROUTED_COLUMNS);
                let built = if fp8 {
                    Fp32Gemm::fp8_143_panel_nk(
                        cand,
                        DSA_HEAD_DIM,
                        k_len,
                        Fp8Matrix::new(q_sub.address(), q_sub.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
                        Fp8Matrix::new(k_mat.address(), k_mat.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
                        Fp32Matrix::new(sc_sub.address(), sc_sub.bytes(), k_len),
                    )
                } else {
                    Fp32Gemm::bf16_panel_nk(
                        cand,
                        DSA_HEAD_DIM,
                        k_len,
                        Bf16Matrix::new(q_sub.address(), q_sub.bytes(), DSA_HEAD_DIM),
                        Bf16Matrix::new(k_mat.address(), k_mat.bytes(), DSA_HEAD_DIM),
                        Fp32Matrix::new(sc_sub.address(), sc_sub.bytes(), k_len),
                    )
                };
                if let Some(paneled) = built.ok().and_then(|g| g.with_panel_walk(ph, cols, fp8)) {
                    steps.push(DsaStep::Product(Operation::Fp32(paneled)));
                    m_off += cand;
                    continue;
                }
            }
        }
        // 3. Standard fallback for small M (< 256) or non-panel remainders.
        let chunk = rem.min(MAX_M);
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

/// Emits contiguous batched PV GEMMs `P [M, k_len] x V [k_len, 256] -> ao_part [M, 256]` (F32)
/// across all `k_len <= 8,192`:
/// - `k_len <= 4,096` and `M >= 1,024`: tries `with_split_loop(keep)` where `keep = k_len * el <= 4,096`.
/// - Otherwise (including `4,096 < k_len <= 8,192`): chunks up to `MAX_M` (`2,048`) and uses
///   `with_split_rows()` (512-row tiles qualified up to `K = 8,192`) with clean fallback.
// TODO(rusty-bends-overhaul): prove emitted PV GEMMs partition `[0, m_total)` disjointly and
// completely with zero out-of-bounds reads/writes on `p`, `v_mat`, and `ao_part` for all
// `128 <= k_len <= 8,192` (multiple of 128) and `m_total >= 1`.
fn emit_contig_pv_gemms(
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
    let keep_v = u64::from(k_len) * p_el <= 4096;
    let mut m_off = 0u32;
    while m_off < m_total {
        let rem = m_total - m_off;
        if k_len <= 4096 && rem >= 1024 && (rem > MAX_M || rem.is_multiple_of(512)) {
            let cand = rem.min(8192) & !511;
            if cand >= 1024 {
                let p_sub = p.subspan(u64::from(m_off) * p_row_b, u64::from(cand) * p_row_b)?;
                let ao_sub =
                    ao_part.subspan(u64::from(m_off) * ao_row_b, u64::from(cand) * ao_row_b)?;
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
                if let Some(looped) = built.ok().and_then(|g| g.with_split_loop(keep_v)) {
                    steps.push(DsaStep::Product(Operation::Fp32(looped)));
                    m_off += cand;
                    continue;
                }
            }
        }
        let chunk = rem.min(MAX_M);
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

/// Lowers one wave (`wave_rows <= work.wave_rows`) of Exact-Mask Contiguous-KV DSA starting at
/// query row `wave_q0`. When `emit_kv_write` is `true` (wave 0), writes all `total_kv_rows` into
/// the KV cache and prepares contiguous `[0, work.active_keys)` KV ONCE across all waves.
///
/// When `wave_rows > work.sub_q`, emits any partial trailing slice (`wave_rows % sub_q`) FIRST
/// so reused scratch write extents (`scores`/`p`/`stats`/`ao_part`) are monotonically
/// non-decreasing for `Dag::with_tiled_reuse`.
// TODO(rusty-bends-overhaul): prove sub-tile order partitions `[wave_q0, wave_q0 + wave_rows)`
// exactly once with monotonically non-decreasing write extents on all spans in `work.reuse_spans()`.
#[allow(clippy::too_many_arguments)]
pub fn lower_contig_kv_attention_wave(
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
    out_pos: Span,
    work: &DsaContigKvWork,
    ao: Span,
) -> Result<Vec<DsaStep>> {
    if wave_rows == 0 || wave_rows > work.wave_rows {
        return Err(format!(
            "lower_contig_kv_attention_wave invalid wave_rows={wave_rows} (work.wave_rows={})",
            work.wave_rows
        )
        .into());
    }
    if work.active_keys > cache.max_len || work.active_keys > DSA_CONTIG_KV_MAX_KEYS {
        return Err(format!(
            "lower_contig_kv_attention_wave active_keys={} exceeds max_len={} or {DSA_CONTIG_KV_MAX_KEYS}",
            work.active_keys, cache.max_len
        )
        .into());
    }
    if work.fp8_mme && !geom.is_fp8_kv() {
        return Err("DsaContigKvWork(fp8_mme=true) requires FP8 KV cache".into());
    }

    let k_len = work.active_keys;
    let fp8 = work.fp8_mme;
    let mut steps = Vec::with_capacity(32);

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
                .ok_or("contig-KV FP8 KV requires cache.kv_scale")?;
            let kd = work.k_dense.ok_or("DsaContigKvWork missing k_dense")?;
            let vd = work.v_dense.ok_or("DsaContigKvWork missing v_dense")?;
            if fp8 {
                let ksd = work.ks_dense.ok_or("DsaContigKvWork missing ks_dense")?;
                let vsd = work.vs_dense.ok_or("DsaContigKvWork missing vs_dense")?;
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

    let (k_mat, v_mat) = if geom.is_fp8_kv() {
        (
            work.k_dense.ok_or("DsaContigKvWork missing k_dense")?,
            work.v_dense.ok_or("DsaContigKvWork missing v_dense")?,
        )
    } else {
        let kv_bytes = u64::from(k_len) * u64::from(DSA_HEAD_DIM) * 2;
        (
            cache.k_cache.subspan(0, kv_bytes)?,
            cache.v_cache.subspan(0, kv_bytes)?,
        )
    };

    let q_tok_bytes = u64::from(geom.q_heads * DSA_HEAD_DIM) * 2;
    let q_fp8_tok_bytes = u64::from(geom.q_heads * DSA_HEAD_DIM);
    let q_sc_tok_bytes = u64::from(64 * geom.q_heads) * 4;
    let op_tok_bytes = u64::from(geom.topk) * 4;
    let sc_tok_bytes = u64::from(geom.q_heads * k_len) * 4;
    let p_tok_bytes = u64::from(geom.q_heads * k_len) * if fp8 { 1 } else { 2 };
    let st_tok_bytes = u64::from(64 * 2 * geom.q_heads) * 4;
    let aop_tok_bytes = u64::from(geom.q_heads * DSA_HEAD_DIM) * 4;

    // Order sub-tiles so any partial trailing slice runs FIRST (monotonic reused span extents!).
    let mut slices: Vec<(u32, u32)> = Vec::with_capacity(wave_rows.div_ceil(work.sub_q) as usize);
    let rem = wave_rows % work.sub_q;
    let full_end = wave_rows - rem;
    if rem > 0 {
        slices.push((full_end, rem));
    }
    let mut off = 0u32;
    while off < full_end {
        slices.push((off, work.sub_q));
        off += work.sub_q;
    }

    for (rel_q0, sub_rows) in slices {
        let abs_q0 = wave_q0 + rel_q0;
        let aq_u = u64::from(abs_q0);
        let sr_u = u64::from(sub_rows);

        let q_sub = q.subspan(aq_u * q_tok_bytes, sr_u * q_tok_bytes)?;
        let op_sub = out_pos.subspan(aq_u * op_tok_bytes, sr_u * op_tok_bytes)?;
        let ao_sub = ao.subspan(aq_u * q_tok_bytes, sr_u * q_tok_bytes)?;
        let sc_sub = work.scores.subspan(0, sr_u * sc_tok_bytes)?;
        let p_sub = work.p.subspan(0, sr_u * p_tok_bytes)?;
        let st_sub = work.stats.subspan(0, sr_u * st_tok_bytes)?;
        let aop_sub = work.ao_part.subspan(0, sr_u * aop_tok_bytes)?;
        let m_total = geom.q_heads * sub_rows;

        if fp8 {
            let qf_sub = work
                .q_fp8
                .ok_or("DsaContigKvWork missing q_fp8")?
                .subspan(0, sr_u * q_fp8_tok_bytes)?;
            let qs_sub = work
                .q_scale
                .ok_or("DsaContigKvWork missing q_scale")?
                .subspan(0, sr_u * q_sc_tok_bytes)?;
            let ksd = work.ks_dense.ok_or("DsaContigKvWork missing ks_dense")?;
            let vsd = work.vs_dense.ok_or("DsaContigKvWork missing vs_dense")?;

            steps.push(lower_q_quant_fp8(geom, sub_rows, q_sub, qf_sub, qs_sub)?);
            emit_contig_qk_gemms(m_total, k_len, true, qf_sub, k_mat, sc_sub, &mut steps)?;
            steps.push(lower_softmax_masked_fp8(
                geom,
                sub_rows,
                k_len,
                coff + abs_q0,
                sc_sub,
                cursor,
                op_sub,
                qs_sub,
                ksd,
                vsd,
                p_sub,
                st_sub,
            )?);
            emit_contig_pv_gemms(m_total, k_len, true, p_sub, v_mat, aop_sub, &mut steps)?;
            steps.push(lower_out(geom, sub_rows, aop_sub, st_sub, ao_sub)?);
        } else {
            emit_contig_qk_gemms(m_total, k_len, false, q_sub, k_mat, sc_sub, &mut steps)?;
            steps.push(lower_softmax_masked_bf16(
                geom,
                sub_rows,
                k_len,
                coff + abs_q0,
                sc_sub,
                cursor,
                op_sub,
                p_sub,
                st_sub,
            )?);
            emit_contig_pv_gemms(m_total, k_len, false, p_sub, v_mat, aop_sub, &mut steps)?;
            steps.push(lower_out(geom, sub_rows, aop_sub, st_sub, ao_sub)?);
        }
    }

    Ok(steps)
}

/// Lowers Exact-Mask Contiguous-KV DSA (`2,048 < active_keys <= 8,192`) across one or more
/// `<= work.wave_rows` waves (`1` wave for `rows <= 256`, `4` waves for `rows = 1,024`).
#[allow(clippy::too_many_arguments)]
pub fn lower_contig_kv_attention(
    geom: DsaGeometry,
    rows: u32,
    coff: u32,
    q: Span,
    k_in: Span,
    v_in: Span,
    cache: &DsaLayerCache,
    cursor: Span,
    out_pos: Span,
    work: &DsaContigKvWork,
    ao: Span,
) -> Result<Vec<Vec<DsaStep>>> {
    if rows == 0 {
        return Err("lower_contig_kv_attention requires rows >= 1".into());
    }
    let mut waves = Vec::with_capacity(rows.div_ceil(work.wave_rows) as usize);
    let mut wave_q0 = 0u32;
    while wave_q0 < rows {
        let wave_rows = (rows - wave_q0).min(work.wave_rows);
        waves.push(lower_contig_kv_attention_wave(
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
            out_pos,
            work,
            ao,
        )?);
        wave_q0 += wave_rows;
    }
    Ok(waves)
}
