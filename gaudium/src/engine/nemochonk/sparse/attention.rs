//! Attention over the selected keys, and the write to the residuals.

use super::{DSA_HEAD_DIM, GAUDI2_FP8_BIAS};
use super::geometry::{DsaGeometry, DsaLayerCache, DsaStep, DSA_FP8_MME_MIN_ROWS};
use super::steps::{
    lower_gather, lower_gather_fp8_mme, lower_kv_write, lower_out, lower_q_quant_fp8,
    lower_softmax, lower_softmax_fp8,
};
use crate::engine::direct_order;
use crate::engine::direct_graph::{Result, CORES};
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::Operation;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Fp8Matrix};

/// Balanced `NS` slice factor for `dsa_gather` so every canonical tile width (`1, 4, 8, 16, 24,
/// 27, 32, 64, 256, 512, 1,024`) distributes evenly across all 24 TPC cores with minimal wave tail.
pub const fn balanced_gather_ns(rows: u32) -> u32 {
    if rows == 0 {
        1
    } else if rows < CORES && CORES.is_multiple_of(rows) {
        CORES / rows
    } else if rows.is_multiple_of(CORES) {
        1
    } else {
        // Compute gcd(rows, 24) and use 24 / gcd when it keeps total blocks <= 256 (e.g., T=27 -> ns=8 -> 216 = 9x24; T=32 -> ns=3 -> 96 = 4x24).
        let mut a = rows;
        let mut b = CORES;
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        let mult = CORES / a;
        if mult <= 8 && rows * mult <= 256 {
            mult
        } else {
            let q = CORES / rows;
            if q == 0 { 1 } else { q }
        }
    }
}

/// Ping-pong HBM scratch layout for [`lower_sparse_attention_tiled`].
///
/// Holds two reused ping-pong banks (`kg`, `vg`, `p`, `stats`, plus optional FP8 MME per-bank
/// scale/query spans `ks_g`, `vs_g`, `q_fp8`, `q_scale` when `geom.use_fp8_mme(wave_rows)`, each
/// sized for `tile_q <= 64` rows) so `dsa_gather(tile q+1)` on TPC overlaps `MME QK + MME PV(tile q)`
/// under [`dsa_dag_predecessors`], plus single-assignment per-wave `scores` and `ao_part` spans
/// (`wave_rows >= tile_q`) so every per-row `Fp32Gemm` write stays disjoint and satisfies
/// `Dag::with_tiled_reuse` for any `wave_rows`.
///
/// At defaults (`tile_q = 32, wave_rows = 256`), total scratch is **209.0 MiB** Flash (`168.5 MiB`
/// Nano) in BF16 MME mode, shrinking to **143.0 MiB** Flash (`104.0 MiB` Nano) when
/// `GAUDIUM_NEMO_DSA_FP8_MME=1` keeps `kg`/`vg`/`p` in FP8 (`1 B/elem`).
#[derive(Debug, Clone, Copy)]
pub struct DsaAttnTiledWork {
    pub tile_q: u32,
    pub wave_rows: u32,
    /// `true` iff this workspace was carved for opt-in FP8 MME (`GAUDIUM_NEMO_DSA_FP8_MME=1`,
    /// `KV = FP8`, `wave_rows >= 16`): `kg`/`vg`/`p` hold 1-byte FP8 and the optional FP8 spans
    /// below are populated.
    pub fp8_mme: bool,
    /// Ping-pong gathered keys: `2 x {256, topk, tile_q}` (BF16 or FP8 if `fp8_mme`).
    pub kg: [Span; 2],
    /// Ping-pong gathered values: `2 x {256, topk, tile_q}` (VPERM'd BF16, or linear FP8 if `fp8_mme`).
    pub vg: [Span; 2],
    /// Ping-pong softmax probs: `2 x {topk, H_q, tile_q}` (interleaved BF16, or linear FP8 if `fp8_mme`).
    pub p: [Span; 2],
    /// Ping-pong F32 softmax stats `(m, s)`: `2 x {64, 2, H_q, tile_q}` (reused).
    pub stats: [Span; 2],
    /// Ping-pong gathered F32 K row scales: `2 x {topk, tile_q}` (`Some` iff `fp8_mme`).
    pub ks_g: Option<[Span; 2]>,
    /// Ping-pong gathered F32 V row scales: `2 x {topk, tile_q}` (`Some` iff `fp8_mme`).
    pub vs_g: Option<[Span; 2]>,
    /// Ping-pong quantized FP8 queries: `2 x {256, H_q, tile_q}` (`Some` iff `fp8_mme`).
    pub q_fp8: Option<[Span; 2]>,
    /// Ping-pong F32 query row scales: `2 x {64, H_q, tile_q}` (`Some` iff `fp8_mme`).
    pub q_scale: Option<[Span; 2]>,
    /// Single-assignment per-wave F32 attention scores: `{topk, H_q, wave_rows}`.
    pub scores: Span,
    /// Single-assignment per-wave F32 PV partials: `{256, H_q, wave_rows}`.
    pub ao_part: Span,
    pub used_bytes: u64,
}

impl DsaAttnTiledWork {
    /// Exact 128-byte-aligned HBM scratch bytes required for `tile_q` ping-pong banks plus
    /// `wave_rows` single-assignment `scores`/`ao_part` storage.
    // TODO(rusty-bends-overhaul): prove bytes_needed(geom, tile_q, wave_rows) == used_bytes
    // produced by bind(), all carved spans (10 BF16 / 18 FP8) are 128B-aligned, pairwise disjoint,
    // inside scratch, and FP8 bytes_needed <= BF16 bytes_needed for all valid geometries.
    pub const fn bytes_needed(geom: DsaGeometry, tile_q: u32, wave_rows: u32) -> u64 {
        let tq = tile_q as u64;
        let wq = wave_rows as u64;
        let k = geom.topk as u64;
        let hq = geom.q_heads as u64;
        let d = DSA_HEAD_DIM as u64;
        let fp8 = geom.use_fp8_mme(wave_rows)
            || (wave_rows < DSA_FP8_MME_MIN_ROWS && geom.use_fp8_mme_decode(wave_rows));
        let el = if fp8 { 1u64 } else { 2u64 };
        let base_bank = (d * k * tq * el).next_multiple_of(128)
            + (d * k * tq * el).next_multiple_of(128)
            + (k * hq * tq * el).next_multiple_of(128)
            + (64 * 2 * hq * tq * 4).next_multiple_of(128);
        let fp8_extra = if fp8 {
            (k * tq * 4).next_multiple_of(128)
                + (k * tq * 4).next_multiple_of(128)
                + (d * hq * tq).next_multiple_of(128)
                + (64 * hq * tq * 4).next_multiple_of(128)
        } else {
            0
        };
        let wave_single =
            (k * hq * wq * 4).next_multiple_of(128) + (d * hq * wq * 4).next_multiple_of(128);
        2 * (base_bank + fp8_extra) + wave_single
    }

    /// Carves the ping-pong reused spans (`8` BF16 or `16` FP8) and `2` per-wave spans
    /// (pairwise-disjoint, 128B-aligned) from `scratch`.
    pub fn bind(scratch: Span, geom: DsaGeometry, tile_q: u32, wave_rows: u32) -> Result<Self> {
        if tile_q == 0 || tile_q as usize > direct_order::MAX_WAITS {
            return Err(format!(
                "DsaAttnTiledWork requires tile_q in 1..={}, got {tile_q}",
                direct_order::MAX_WAITS
            )
            .into());
        }
        if wave_rows < tile_q {
            return Err(format!(
                "DsaAttnTiledWork requires wave_rows >= tile_q, got {wave_rows} < {tile_q}"
            )
            .into());
        }
        let need = Self::bytes_needed(geom, tile_q, wave_rows);
        if scratch.bytes() < need {
            return Err(format!(
                "DsaAttnTiledWork scratch too small: {} B < {need} B (tile_q={tile_q}, wave_rows={wave_rows})",
                scratch.bytes()
            )
            .into());
        }
        let fp8_mme = geom.use_fp8_mme(wave_rows)
            || (wave_rows < DSA_FP8_MME_MIN_ROWS && geom.use_fp8_mme_decode(wave_rows));
        let el = if fp8_mme { 1u64 } else { 2u64 };
        let mut off = 0u64;
        let mut take = |bytes: u64| -> Result<Span> {
            let aligned = bytes.next_multiple_of(128);
            let sp = scratch.subspan(off, bytes)?;
            off += aligned;
            Ok(sp)
        };
        let tq = u64::from(tile_q);
        let wq = u64::from(wave_rows);
        let k = u64::from(geom.topk);
        let hq = u64::from(geom.q_heads);
        let d = u64::from(DSA_HEAD_DIM);
        let mut kg = [scratch; 2];
        let mut vg = [scratch; 2];
        let mut p = [scratch; 2];
        let mut stats = [scratch; 2];
        let mut ks_g_arr = [scratch; 2];
        let mut vs_g_arr = [scratch; 2];
        let mut q_fp8_arr = [scratch; 2];
        let mut q_scale_arr = [scratch; 2];
        for b in 0..2 {
            kg[b] = take(d * k * tq * el)?;
            vg[b] = take(d * k * tq * el)?;
            p[b] = take(k * hq * tq * el)?;
            stats[b] = take(64 * 2 * hq * tq * 4)?;
            if fp8_mme {
                ks_g_arr[b] = take(k * tq * 4)?;
                vs_g_arr[b] = take(k * tq * 4)?;
                q_fp8_arr[b] = take(d * hq * tq)?;
                q_scale_arr[b] = take(64 * hq * tq * 4)?;
            }
        }
        let scores = take(k * hq * wq * 4)?;
        let ao_part = take(d * hq * wq * 4)?;
        Ok(Self {
            tile_q,
            wave_rows,
            fp8_mme,
            kg,
            vg,
            p,
            stats,
            ks_g: fp8_mme.then_some(ks_g_arr),
            vs_g: fp8_mme.then_some(vs_g_arr),
            q_fp8: fp8_mme.then_some(q_fp8_arr),
            q_scale: fp8_mme.then_some(q_scale_arr),
            scores,
            ao_part,
            used_bytes: off,
        })
    }

    /// All reused ping-pong spans (`8` BF16 or `16` FP8) to pass to `Dag::with_tiled_reuse`
    /// (`scores` & `ao_part` are single-assignment within every wave and never need reuse).
    pub fn reuse_spans(&self) -> Vec<Span> {
        let mut out = vec![
            self.kg[0],
            self.kg[1],
            self.vg[0],
            self.vg[1],
            self.p[0],
            self.p[1],
            self.stats[0],
            self.stats[1],
        ];
        if let (Some(ks), Some(vs), Some(qf), Some(qs)) =
            (self.ks_g, self.vs_g, self.q_fp8, self.q_scale)
        {
            out.extend([ks[0], ks[1], vs[0], vs[1], qf[0], qf[1], qs[0], qs[1]]);
        }
        out
    }
}

/// Lowers one wave (`wave_rows <= work.wave_rows`) of ping-pong tiled sparse attention starting at
/// query row `wave_q0`. When `emit_kv_write` is `true`, emits one `dsa_kv_write` covering all
/// `total_kv_rows` first so subsequent waves skip `kv_write` completely.
///
/// Emits any partial trailing tile (`wave_rows % tile_q`) first so every reused ping-pong bank's
/// accessed extent is monotonically non-decreasing (`Dag::with_tiled_reuse` requirement).
#[allow(clippy::too_many_arguments)]
pub fn lower_sparse_attention_tiled_wave(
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
    work: &DsaAttnTiledWork,
    ao: Span,
) -> Result<Vec<DsaStep>> {
    if wave_rows == 0 || wave_rows > work.wave_rows {
        return Err(format!(
            "lower_sparse_attention_tiled_wave invalid wave_rows={wave_rows} (work.wave_rows={})",
            work.wave_rows
        )
        .into());
    }
    let tq = work.tile_q.min(wave_rows);
    let n_full = wave_rows / tq;
    let rem = wave_rows % tq;
    let mut tiles: Vec<(u32, u32)> = Vec::with_capacity(n_full as usize + usize::from(rem > 0));
    // Partial trailing tile first -> monotonic non-decreasing per-bank reuse extents!
    if rem > 0 {
        tiles.push((n_full * tq, rem));
    }
    for ti in 0..n_full {
        tiles.push((ti * tq, tq));
    }

    let fp8 = work.fp8_mme;
    // TODO(rusty-bends-overhaul): prove `work.fp8_mme` matches `geom.is_fp8_kv()` and all optional
    // FP8 bank spans are `Some` whenever `work.fp8_mme` is true, keeping FP8 GEMMs strictly in bounds.
    if fp8 && !geom.is_fp8_kv() {
        return Err("DsaAttnTiledWork(fp8_mme=true) requires FP8 KV cache".into());
    }
    let mut steps = Vec::with_capacity(
        usize::from(emit_kv_write) + (3 + usize::from(fp8)) * tiles.len() + 2 * wave_rows as usize,
    );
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
    }

    let q_tok_bytes = u64::from(geom.q_heads * DSA_HEAD_DIM) * 2;
    let q_fp8_tok_bytes = u64::from(geom.q_heads * DSA_HEAD_DIM);
    let q_sc_tok_bytes = u64::from(64 * geom.q_heads) * 4;
    let kv_el = if fp8 { 1u64 } else { 2u64 };
    let kv_tok_bytes = u64::from(geom.topk * DSA_HEAD_DIM) * kv_el;
    let sc_tok_bytes = u64::from(geom.q_heads * geom.topk) * 4;
    let p_tok_bytes = u64::from(geom.q_heads * geom.topk) * kv_el;
    let st_tok_bytes = u64::from(64 * 2 * geom.q_heads) * 4;
    let aop_tok_bytes = u64::from(geom.q_heads * DSA_HEAD_DIM) * 4;
    let opos_tok_bytes = u64::from(geom.topk) * 4;
    let kv_sc_tok_bytes = u64::from(geom.topk) * 4;

    for (step_i, &(local_q0, nt)) in tiles.iter().enumerate() {
        let bank = step_i & 1;
        let global_q0 = wave_q0 + local_q0;
        let gq0_u = u64::from(global_q0);
        let lq0_u = u64::from(local_q0);
        let nt_u = u64::from(nt);
        let q_sub = q.subspan(gq0_u * q_tok_bytes, nt_u * q_tok_bytes)?;
        let opos_sub = out_pos.subspan(gq0_u * opos_tok_bytes, nt_u * opos_tok_bytes)?;
        let ao_sub = ao.subspan(gq0_u * q_tok_bytes, nt_u * q_tok_bytes)?;

        let kg_sub = work.kg[bank].subspan(0, nt_u * kv_tok_bytes)?;
        let vg_sub = work.vg[bank].subspan(0, nt_u * kv_tok_bytes)?;
        let p_sub = work.p[bank].subspan(0, nt_u * p_tok_bytes)?;
        let st_sub = work.stats[bank].subspan(0, nt_u * st_tok_bytes)?;
        let sc_sub = work.scores.subspan(lq0_u * sc_tok_bytes, nt_u * sc_tok_bytes)?;
        let aop_sub = work.ao_part.subspan(lq0_u * aop_tok_bytes, nt_u * aop_tok_bytes)?;

        if fp8 {
            let kv_scale = cache
                .kv_scale
                .ok_or("FP8 MME tiled attention requires cache.kv_scale")?;
            let ks_sub = work
                .ks_g
                .ok_or("DsaAttnTiledWork missing ks_g")?[bank]
                .subspan(0, nt_u * kv_sc_tok_bytes)?;
            let vs_sub = work
                .vs_g
                .ok_or("DsaAttnTiledWork missing vs_g")?[bank]
                .subspan(0, nt_u * kv_sc_tok_bytes)?;
            let qf_sub = work
                .q_fp8
                .ok_or("DsaAttnTiledWork missing q_fp8")?[bank]
                .subspan(0, nt_u * q_fp8_tok_bytes)?;
            let qs_sub = work
                .q_scale
                .ok_or("DsaAttnTiledWork missing q_scale")?[bank]
                .subspan(0, nt_u * q_sc_tok_bytes)?;

            steps.push(lower_gather_fp8_mme(
                geom,
                nt,
                cache.max_len,
                balanced_gather_ns(nt),
                cache.k_cache,
                cache.v_cache,
                kv_scale,
                opos_sub,
                kg_sub,
                vg_sub,
                ks_sub,
                vs_sub,
            )?);
            steps.push(lower_q_quant_fp8(geom, nt, q_sub, qf_sub, qs_sub)?);

            for t in 0..nt_u {
                let qt = qf_sub.subspan(t * q_fp8_tok_bytes, q_fp8_tok_bytes)?;
                let kgt = kg_sub.subspan(t * kv_tok_bytes, kv_tok_bytes)?;
                let sct = sc_sub.subspan(t * sc_tok_bytes, sc_tok_bytes)?;
                let g = Fp32Gemm::fp8_143(
                    geom.q_heads,
                    DSA_HEAD_DIM,
                    geom.topk,
                    BLayout::Nk,
                    Fp8Matrix::new(qt.address(), qt.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
                    Fp8Matrix::new(kgt.address(), kgt.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
                    Fp32Matrix::new(sct.address(), sct.bytes(), geom.topk),
                )?;
                steps.push(DsaStep::Product(Operation::Fp32(g)));
            }

            steps.push(lower_softmax_fp8(
                geom,
                nt,
                geom.topk,
                coff + global_q0,
                false,
                sc_sub,
                cursor,
                qs_sub,
                ks_sub,
                vs_sub,
                p_sub,
                st_sub,
            )?);

            for t in 0..nt_u {
                let pt = p_sub.subspan(t * p_tok_bytes, p_tok_bytes)?;
                let vgt = vg_sub.subspan(t * kv_tok_bytes, kv_tok_bytes)?;
                let aot = aop_sub.subspan(t * aop_tok_bytes, aop_tok_bytes)?;
                let g = Fp32Gemm::fp8_143(
                    geom.q_heads,
                    geom.topk,
                    DSA_HEAD_DIM,
                    BLayout::Kn,
                    Fp8Matrix::new(pt.address(), pt.bytes(), geom.topk, GAUDI2_FP8_BIAS),
                    Fp8Matrix::new(vgt.address(), vgt.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
                    Fp32Matrix::new(aot.address(), aot.bytes(), DSA_HEAD_DIM),
                )?;
                steps.push(DsaStep::Product(Operation::Fp32(g)));
            }

            steps.push(lower_out(geom, nt, aop_sub, st_sub, ao_sub)?);
            continue;
        }

        steps.push(lower_gather(
            geom,
            nt,
            cache.max_len,
            balanced_gather_ns(nt),
            cache.k_cache,
            cache.v_cache,
            cache.kv_scale,
            opos_sub,
            kg_sub,
            vg_sub,
        )?);

        for t in 0..nt_u {
            let qt = q_sub.subspan(t * q_tok_bytes, q_tok_bytes)?;
            let kgt = kg_sub.subspan(t * kv_tok_bytes, kv_tok_bytes)?;
            let sct = sc_sub.subspan(t * sc_tok_bytes, sc_tok_bytes)?;
            let g = Fp32Gemm::new(
                geom.q_heads,
                DSA_HEAD_DIM,
                geom.topk,
                BLayout::Nk,
                Bf16Matrix::new(qt.address(), qt.bytes(), DSA_HEAD_DIM),
                Bf16Matrix::new(kgt.address(), kgt.bytes(), DSA_HEAD_DIM),
                Fp32Matrix::new(sct.address(), sct.bytes(), geom.topk),
            )?;
            steps.push(DsaStep::Product(Operation::Fp32(g)));
        }

        steps.push(lower_softmax(
            geom,
            nt,
            coff + global_q0,
            sc_sub,
            cursor,
            p_sub,
            st_sub,
        )?);

        for t in 0..nt_u {
            let pt = p_sub.subspan(t * p_tok_bytes, p_tok_bytes)?;
            let vgt = vg_sub.subspan(t * kv_tok_bytes, kv_tok_bytes)?;
            let aot = aop_sub.subspan(t * aop_tok_bytes, aop_tok_bytes)?;
            let g = Fp32Gemm::new(
                geom.q_heads,
                geom.topk,
                DSA_HEAD_DIM,
                BLayout::Kn,
                Bf16Matrix::new(pt.address(), pt.bytes(), geom.topk),
                Bf16Matrix::new(vgt.address(), vgt.bytes(), DSA_HEAD_DIM),
                Fp32Matrix::new(aot.address(), aot.bytes(), DSA_HEAD_DIM),
            )?;
            steps.push(DsaStep::Product(Operation::Fp32(g)));
        }

        steps.push(lower_out(geom, nt, aop_sub, st_sub, ao_sub)?);
    }
    Ok(steps)
}

/// Lowers sparse attention over gathered top-2,048 positions `out_pos {topk, T}` into one or more
/// `<= work.wave_rows` ping-pong tiled DAGs (`1` DAG for `T <= 256`, `4` DAGs for `T = 1,024` at
/// default `DSA_ATTN_WAVE_Q = 256`), overlapping `dsa_gather(tile q+1)` on TPC with
/// `MME QK + MME PV(tile q)` while keeping transient HBM scratch at `209 MiB` Flash (`168.5 MiB`
/// Nano) vs `4,352 MiB` untiled. Produces bit-exact identical output to [`lower_sparse_attention`]
/// for every `rows >= 1`.
#[allow(clippy::too_many_arguments)]
pub fn lower_sparse_attention_tiled(
    geom: DsaGeometry,
    rows: u32,
    coff: u32,
    q: Span,
    k_in: Span,
    v_in: Span,
    cache: &DsaLayerCache,
    cursor: Span,
    out_pos: Span,
    work: &DsaAttnTiledWork,
    ao: Span,
) -> Result<Vec<Vec<DsaStep>>> {
    if rows == 0 {
        return Err("lower_sparse_attention_tiled requires rows >= 1".into());
    }
    let mut waves = Vec::with_capacity(rows.div_ceil(work.wave_rows) as usize);
    let mut wave_q0 = 0u32;
    while wave_q0 < rows {
        let wave_rows = (rows - wave_q0).min(work.wave_rows);
        waves.push(lower_sparse_attention_tiled_wave(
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

/// Lowers sparse attention over gathered top-2,048 positions `out_pos {topk, T}`:
/// `dsa_kv_write` -> `dsa_gather` -> per-token MME QK -> `dsa_softmax` -> per-token MME PV -> `dsa_out`.
#[allow(clippy::too_many_arguments)]
pub fn lower_sparse_attention(
    geom: DsaGeometry,
    rows: u32,
    coff: u32,
    q: Span,
    k_in: Span,
    v_in: Span,
    cache: &DsaLayerCache,
    cursor: Span,
    out_pos: Span,
    kg: Span,
    vg: Span,
    scores: Span,
    p: Span,
    stats: Span,
    ao_part: Span,
    ao: Span,
) -> Result<Vec<DsaStep>> {
    let mut steps = Vec::with_capacity(4 + 2 * rows as usize);
    steps.push(lower_kv_write(
        geom,
        rows,
        cache.max_len,
        coff,
        k_in,
        v_in,
        cursor,
        cache.k_cache,
        cache.v_cache,
        cache.kv_scale,
    )?);
    let ns_g = balanced_gather_ns(rows);
    steps.push(lower_gather(
        geom,
        rows,
        cache.max_len,
        ns_g,
        cache.k_cache,
        cache.v_cache,
        cache.kv_scale,
        out_pos,
        kg,
        vg,
    )?);

    // Per-token MME QK: Q[t] [H_q, 256] x Kg[t] [topk, 256]^T -> scores[t] [H_q, topk] (F32)
    let q_tok_bytes = u64::from(geom.q_heads * DSA_HEAD_DIM) * 2;
    let kv_tok_bytes = u64::from(geom.topk * DSA_HEAD_DIM) * 2;
    let sc_tok_bytes = u64::from(geom.q_heads * geom.topk) * 4;
    for t in 0..u64::from(rows) {
        let qt = q.subspan(t * q_tok_bytes, q_tok_bytes)?;
        let kgt = kg.subspan(t * kv_tok_bytes, kv_tok_bytes)?;
        let sct = scores.subspan(t * sc_tok_bytes, sc_tok_bytes)?;
        let g = Fp32Gemm::new(
            geom.q_heads,
            DSA_HEAD_DIM,
            geom.topk,
            BLayout::Nk,
            Bf16Matrix::new(qt.address(), qt.bytes(), DSA_HEAD_DIM),
            Bf16Matrix::new(kgt.address(), kgt.bytes(), DSA_HEAD_DIM),
            Fp32Matrix::new(sct.address(), sct.bytes(), geom.topk),
        )?;
        steps.push(DsaStep::Product(Operation::Fp32(g)));
    }

    steps.push(lower_softmax(geom, rows, coff, scores, cursor, p, stats)?);

    // Per-token MME PV: P[t] [H_q, topk] x Vg[t] [topk, 256] -> ao_part[t] [H_q, 256] (F32)
    let p_tok_bytes = u64::from(geom.q_heads * geom.topk) * 2;
    let ao_tok_bytes = u64::from(geom.q_heads * DSA_HEAD_DIM) * 4;
    for t in 0..u64::from(rows) {
        let pt = p.subspan(t * p_tok_bytes, p_tok_bytes)?;
        let vgt = vg.subspan(t * kv_tok_bytes, kv_tok_bytes)?;
        let aot = ao_part.subspan(t * ao_tok_bytes, ao_tok_bytes)?;
        let g = Fp32Gemm::new(
            geom.q_heads,
            geom.topk,
            DSA_HEAD_DIM,
            BLayout::Kn,
            Bf16Matrix::new(pt.address(), pt.bytes(), geom.topk),
            Bf16Matrix::new(vgt.address(), vgt.bytes(), DSA_HEAD_DIM),
            Fp32Matrix::new(aot.address(), aot.bytes(), DSA_HEAD_DIM),
        )?;
        steps.push(DsaStep::Product(Operation::Fp32(g)));
    }

    steps.push(lower_out(geom, rows, ao_part, stats, ao)?);
    Ok(steps)
}

/// Single-assignment HBM scratch layout for untiled decode / speculative verify / MTP-3 sparse
/// attention ([`lower_sparse_attention_decode`]).
///
/// Automatically selects BF16 MME (default) or opt-in FP8 MME (`GAUDIUM_NEMO_DSA_FP8_MME_DECODE=1`,
/// `KV = FP8`, `rows in 1..=16`) via [`DsaGeometry::use_fp8_mme_decode`]. Every span is written
/// at most once per layer/step (zero intra-DAG reuse spans required). FP8 MME shrinks transient
/// scratch by **42.6%** on Flash (`1.391` vs `2.422 MiB/row`) and **45.6%** on Nano (`1.203` vs
/// `2.211 MiB/row`) while cutting gathered K/V + probability + Q/scale HBM traffic by **48.5%**.
#[derive(Debug, Clone, Copy)]
pub struct DsaAttnDecodeWork {
    pub rows: u32,
    /// `true` iff carved for opt-in FP8 MME decode/MTP (`GAUDIUM_NEMO_DSA_FP8_MME_DECODE=1`,
    /// `KV = FP8`, `1 <= rows <= 16`).
    pub fp8_mme: bool,
    /// Gathered keys `{256, topk, rows}` (BF16 or FP8 if `fp8_mme`).
    pub kg: Span,
    /// Gathered values `{256, topk, rows}` (VPERM'd BF16, or linear FP8 if `fp8_mme`).
    pub vg: Span,
    /// Gathered F32 K row scales `{topk, rows}` (`Some` iff `fp8_mme`).
    pub ks_g: Option<Span>,
    /// Gathered F32 V row scales `{topk, rows}` (`Some` iff `fp8_mme`).
    pub vs_g: Option<Span>,
    /// Quantized FP8 queries `{256, H_q, rows}` (`Some` iff `fp8_mme`).
    pub q_fp8: Option<Span>,
    /// Per-`(h, t)` F32 query scales `{64, H_q, rows}` (`Some` iff `fp8_mme`).
    pub q_scale: Option<Span>,
    /// F32 attention scores `{topk, H_q, rows}`.
    pub scores: Span,
    /// Softmax probabilities `{topk, H_q, rows}` (interleaved BF16, or linear FP8 if `fp8_mme`).
    pub p: Span,
    /// F32 softmax stats `(m, s)` `{64, 2, H_q, rows}`.
    pub stats: Span,
    /// F32 PV partials `{256, H_q, rows}`.
    pub ao_part: Span,
    pub used_bytes: u64,
}

impl DsaAttnDecodeWork {
    /// Exact 128-byte-aligned HBM scratch bytes required for untiled decode/verify/MTP sparse
    /// attention of width `rows`.
    // TODO(rusty-bends-overhaul): prove `bytes_needed(geom, rows) == used_bytes` produced by
    // `bind()`, all carved spans (`6` BF16 / `10` FP8) are 128B-aligned, pairwise disjoint, inside
    // `scratch`, and `FP8 bytes_needed < BF16 bytes_needed` for every valid geometry and `rows >= 1`.
    pub const fn bytes_needed(geom: DsaGeometry, rows: u32) -> u64 {
        let r = rows as u64;
        let k = geom.topk as u64;
        let hq = geom.q_heads as u64;
        let d = DSA_HEAD_DIM as u64;
        let fp8 = geom.use_fp8_mme_decode(rows);
        let el = if fp8 { 1u64 } else { 2u64 };
        let core = (d * k * r * el).next_multiple_of(128)
            + (d * k * r * el).next_multiple_of(128)
            + (k * hq * r * 4).next_multiple_of(128)
            + (k * hq * r * el).next_multiple_of(128)
            + (64 * 2 * hq * r * 4).next_multiple_of(128)
            + (d * hq * r * 4).next_multiple_of(128);
        let fp8_extra = if fp8 {
            (k * r * 4).next_multiple_of(128)
                + (k * r * 4).next_multiple_of(128)
                + (d * hq * r).next_multiple_of(128)
                + (64 * hq * r * 4).next_multiple_of(128)
        } else {
            0
        };
        core + fp8_extra
    }

    /// Carves all pairwise-disjoint 128B-aligned spans for untiled decode/verify/MTP attention.
    pub fn bind(scratch: Span, geom: DsaGeometry, rows: u32) -> Result<Self> {
        if rows == 0 {
            return Err("DsaAttnDecodeWork requires rows >= 1".into());
        }
        let need = Self::bytes_needed(geom, rows);
        if scratch.bytes() < need {
            return Err(format!(
                "DsaAttnDecodeWork scratch too small: {} B < {need} B (rows={rows})",
                scratch.bytes()
            )
            .into());
        }
        let fp8_mme = geom.use_fp8_mme_decode(rows);
        let el = if fp8_mme { 1u64 } else { 2u64 };
        let r = u64::from(rows);
        let k = u64::from(geom.topk);
        let hq = u64::from(geom.q_heads);
        let d = u64::from(DSA_HEAD_DIM);
        let mut off = 0u64;
        let mut take = |bytes: u64| -> Result<Span> {
            let aligned = bytes.next_multiple_of(128);
            let sp = scratch.subspan(off, bytes)?;
            off += aligned;
            Ok(sp)
        };
        let kg = take(d * k * r * el)?;
        let vg = take(d * k * r * el)?;
        let (ks_g, vs_g, q_fp8, q_scale) = if fp8_mme {
            (
                Some(take(k * r * 4)?),
                Some(take(k * r * 4)?),
                Some(take(d * hq * r)?),
                Some(take(64 * hq * r * 4)?),
            )
        } else {
            (None, None, None, None)
        };
        let scores = take(k * hq * r * 4)?;
        let p = take(k * hq * r * el)?;
        let stats = take(64 * 2 * hq * r * 4)?;
        let ao_part = take(d * hq * r * 4)?;
        Ok(Self {
            rows,
            fp8_mme,
            kg,
            vg,
            ks_g,
            vs_g,
            q_fp8,
            q_scale,
            scores,
            p,
            stats,
            ao_part,
            used_bytes: off,
        })
    }
}

/// Lowers untiled decode / speculative verify / MTP-3 sparse attention using [`DsaAttnDecodeWork`].
///
/// - When `!work.fp8_mme` (default `GAUDIUM_NEMO_DSA_FP8_MME_DECODE=0`/unset, BF16 KV, or
///   `rows > 16`), delegates directly to [`lower_sparse_attention`] (100% byte-identical).
/// - When `work.fp8_mme`, keeps gathered `Kg`/`Vg` in FP8 (`dsa_gather_fp8_mme`), quantizes `Q`
///   (`dsa_q_quant_fp8`), runs per-token `Fp32Gemm::fp8_143` QK (`bias 7`), restores scales and
///   quantizes `P` (`dsa_softmax_fp8`), runs per-token `Fp32Gemm::fp8_143` PV (`bias 7`), and
///   finishes with untouched `dsa_out_gaudi2.o`.
// TODO(rusty-bends-overhaul): prove `work.fp8_mme` implies `geom.is_fp8_kv()`, `rows == work.rows`,
// and every optional FP8 span is `Some`, keeping all FP8 MME and TPC spans strictly in bounds.
#[allow(clippy::too_many_arguments)]
pub fn lower_sparse_attention_decode(
    geom: DsaGeometry,
    rows: u32,
    coff: u32,
    q: Span,
    k_in: Span,
    v_in: Span,
    cache: &DsaLayerCache,
    cursor: Span,
    out_pos: Span,
    work: &DsaAttnDecodeWork,
    ao: Span,
) -> Result<Vec<DsaStep>> {
    if rows == 0 || rows != work.rows {
        return Err(format!(
            "lower_sparse_attention_decode rows={rows} != work.rows={}",
            work.rows
        )
        .into());
    }
    if !work.fp8_mme {
        return lower_sparse_attention(
            geom,
            rows,
            coff,
            q,
            k_in,
            v_in,
            cache,
            cursor,
            out_pos,
            work.kg,
            work.vg,
            work.scores,
            work.p,
            work.stats,
            work.ao_part,
            ao,
        );
    }
    if !geom.is_fp8_kv() {
        return Err("DsaAttnDecodeWork(fp8_mme=true) requires FP8 KV cache".into());
    }
    let kv_scale = cache
        .kv_scale
        .ok_or("FP8 MME decode attention requires cache.kv_scale")?;
    let ks_g = work.ks_g.ok_or("DsaAttnDecodeWork missing ks_g")?;
    let vs_g = work.vs_g.ok_or("DsaAttnDecodeWork missing vs_g")?;
    let q_fp8 = work.q_fp8.ok_or("DsaAttnDecodeWork missing q_fp8")?;
    let q_scale = work.q_scale.ok_or("DsaAttnDecodeWork missing q_scale")?;

    let mut steps = Vec::with_capacity(5 + 2 * rows as usize);
    steps.push(lower_kv_write(
        geom,
        rows,
        cache.max_len,
        coff,
        k_in,
        v_in,
        cursor,
        cache.k_cache,
        cache.v_cache,
        cache.kv_scale,
    )?);
    let ns_g = balanced_gather_ns(rows);
    steps.push(lower_gather_fp8_mme(
        geom,
        rows,
        cache.max_len,
        ns_g,
        cache.k_cache,
        cache.v_cache,
        kv_scale,
        out_pos,
        work.kg,
        work.vg,
        ks_g,
        vs_g,
    )?);
    steps.push(lower_q_quant_fp8(geom, rows, q, q_fp8, q_scale)?);

    // Per-token FP8 MME QK: Q_fp8[t] [H_q, 256] x Kg_fp8[t] [topk, 256]^T -> scores[t] [H_q, topk] (F32)
    let q_fp8_tok_bytes = u64::from(geom.q_heads * DSA_HEAD_DIM);
    let kv_tok_bytes = u64::from(geom.topk * DSA_HEAD_DIM);
    let sc_tok_bytes = u64::from(geom.q_heads * geom.topk) * 4;
    for t in 0..u64::from(rows) {
        let qt = q_fp8.subspan(t * q_fp8_tok_bytes, q_fp8_tok_bytes)?;
        let kgt = work.kg.subspan(t * kv_tok_bytes, kv_tok_bytes)?;
        let sct = work.scores.subspan(t * sc_tok_bytes, sc_tok_bytes)?;
        let g = Fp32Gemm::fp8_143(
            geom.q_heads,
            DSA_HEAD_DIM,
            geom.topk,
            BLayout::Nk,
            Fp8Matrix::new(qt.address(), qt.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
            Fp8Matrix::new(kgt.address(), kgt.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
            Fp32Matrix::new(sct.address(), sct.bytes(), geom.topk),
        )?;
        steps.push(DsaStep::Product(Operation::Fp32(g)));
    }

    steps.push(lower_softmax_fp8(
        geom,
        rows,
        geom.topk,
        coff,
        false,
        work.scores,
        cursor,
        q_scale,
        ks_g,
        vs_g,
        work.p,
        work.stats,
    )?);

    // Per-token FP8 MME PV: P_fp8[t] [H_q, topk] x Vg_fp8[t] [topk, 256] -> ao_part[t] [H_q, 256] (F32)
    let p_tok_bytes = u64::from(geom.q_heads * geom.topk);
    let ao_tok_bytes = u64::from(geom.q_heads * DSA_HEAD_DIM) * 4;
    for t in 0..u64::from(rows) {
        let pt = work.p.subspan(t * p_tok_bytes, p_tok_bytes)?;
        let vgt = work.vg.subspan(t * kv_tok_bytes, kv_tok_bytes)?;
        let aot = work.ao_part.subspan(t * ao_tok_bytes, ao_tok_bytes)?;
        let g = Fp32Gemm::fp8_143(
            geom.q_heads,
            geom.topk,
            DSA_HEAD_DIM,
            BLayout::Kn,
            Fp8Matrix::new(pt.address(), pt.bytes(), geom.topk, GAUDI2_FP8_BIAS),
            Fp8Matrix::new(vgt.address(), vgt.bytes(), DSA_HEAD_DIM, GAUDI2_FP8_BIAS),
            Fp32Matrix::new(aot.address(), aot.bytes(), DSA_HEAD_DIM),
        )?;
        steps.push(DsaStep::Product(Operation::Fp32(g)));
    }

    steps.push(lower_out(geom, rows, work.ao_part, work.stats, ao)?);
    Ok(steps)
}
