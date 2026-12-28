//! What a launch of each kernel must hold: the embedding and add steps, MXFP4 unpacking and products, routing, the squared ReLU, the wide residuals and the shared steps.
use super::*;

/// Enforces `direct_df_embed_gaudi2.c`: 1D index space over `rows` (`grid == [rows, 1, 1, 1, 1]`),
/// matching `token_ids {rows}` and `out {dim, rows}` with `dim % 128 == 0`.
// TODO(rusty-bends-overhaul): every direct_df_embed launch covers rows 0..rows exactly once with no OOB writes.
pub(super) fn validate_embed(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    structural::<2>(t, scalars, space)?;
    let [emb, ids, out] = t else {
        return Err(PacketError::Job);
    };
    let rows = ids.size[0];
    let dim = emb.size[0];
    let vocab = emb.size[1];
    if rows == 0
        || dim == 0
        || vocab == 0
        || !dim.is_multiple_of(128)
        || ids.size[1..] != [1, 1, 1, 1]
        || out.size != [dim, rows, 1, 1, 1]
        || space.grid != [rows, 1, 1, 1, 1]
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

/// Enforces `direct_df_add_gaudi2.c`: flat 1D operands `{n}` (`n % 128 == 0`) and 1D index space
/// `grid == [n / 128, 1, 1, 1, 1]`.
// TODO(rusty-bends-overhaul): every direct_df_add launch covers all n/128 BF16 vectors in 1D with no skipped rows.
pub(super) fn validate_bf16_add(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    structural::<2>(t, scalars, space)?;
    let [a, b, out] = t else {
        return Err(PacketError::Job);
    };
    let n = a.size[0];
    if n == 0
        || !n.is_multiple_of(128)
        || a.size[1..] != [1, 1, 1, 1]
        || b.size != a.size
        || out.size != a.size
        || space.grid != [n / 128, 1, 1, 1, 1]
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

/// Structural contract enforced on every staged launch of a NemoChonk kernel:
/// dense cache-line-aligned operands, outputs disjoint from every other operand,
/// index space rooted at the origin covering 1..=24 TPC cores.
// TODO(rusty-bends-overhaul): every admitted launch reads/writes only within its dense aligned
// spans, has no output aliasing any other operand, and partitions into 1..=24 valid TPC boxes.
pub(super) fn structural<const INPUTS: usize>(
    t: &[Tensor],
    _scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    let ok = t.iter().all(|v| {
        v.buffer.address().is_multiple_of(CACHE_LINE)
            && Tensor::dense(v.buffer, &v.size).ok() == Some(*v)
    }) && t.iter().enumerate().skip(INPUTS).all(|(i, o)| {
        t.iter()
            .enumerate()
            .all(|(j, v)| i == j || !o.buffer.overlaps(v.buffer))
    }) && space.base == [0; 5]
        && space.first_tpc == 0
        && worker_count(*space).is_ok();
    if ok {
        Ok(())
    } else {
        Err(PacketError::Job)
    }
}

/// Exact per-kernel index-space & tensor-dimension contracts matching each `.c` file's walked
/// `get_index_space_offset()` / `get_index_space_size()` axes so any grid/shape mismatch is
/// rejected at bind time before touching hardware.
// TODO(rusty-bends-overhaul): every admitted launch covers its exact output domain once with zero OOB reads/writes.

#[inline]
pub(super) fn require(cond: bool) -> Result<(), PacketError> {
    if cond {
        Ok(())
    } else {
        Err(PacketError::Job)
    }
}

/// `mxfp4_deq` / `mxfp4_deq_sel`: walks 3D `{ti: tiles_p, u: U, b: nblk}`.
pub(super) fn validate_deq<const INPUTS: usize, const P_IDX: usize>(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<INPUTS>(t, scalars, space)?;
    let scales = &t[2];
    let out = &t[INPUTS];
    let nblk = scales.size[1];
    let tiles = scales.size[2];
    let p_packed = scalars[P_IDX];
    let p = p_packed & 0xFFFF;
    // kernel mode: mxfp4_deq_gaudi2.c: q_sel = (int)((u_packed >> 16) & 0x3FFFu) - 1
    // kernel mode: mxfp4_deq_gaudi2.c: fast_normal = (int)((u_packed >> 30) & 1u)
    // kernel mode: mxfp4_deq_gaudi2.c: mme_zero = (int)((u_packed >> 31) & 1u)
    let q_sel = ((p_packed >> 16) & 0x3FFF) as i32 - 1;
    require((p_packed & MXFP4_MME_ZERO_FLAG) == 0 || (p_packed & MXFP4_FAST_NORMAL_FLAG) != 0)?;
    require(p > 0 && tiles > 0 && tiles % p == 0 && nblk > 0 && q_sel < p as i32)?;
    let tp = tiles / p;
    let expect_g0 = if q_sel >= 0 { tp } else { tiles };
    let expect_p_out = if q_sel >= 0 { 1 } else { p };
    // TODO(rusty-bends-overhaul): two indexed slots may occupy adjacent N-column ranges of one SRAM row.
    require(tp <= i32::MAX as u32 / 512 && nblk <= i32::MAX as u32 / 32)?;
    // kernel mode: mxfp4_deq_gaudi2.c: paired = get_dim_size(out, 0) == 512 * tp
    // kernel mode: mxfp4_deq_gaudi2.c: 256 * (tt % tp + (paired ? u * tp : 0))
    let paired = INPUTS == 4 && out.size[0] == tp * 512;
    if paired {
        require(p == 1 && q_sel == 0 && out.size[2..] == [1, 1, 1]
            && t[3].size == [2, 1, 1, 1, 1] && crate::engine::lbf16::stream::is_sram_span(out.buffer))?;
    }
    let u = if paired { 2 } else { out.size[2] };
    require(
        u > 0
            && space.grid == [expect_g0, u, nblk, 1, 1]
            && out.size[0] == tp * if paired { 512 } else { 256 }
            // The indexed kernel walks K from scales, with a fixed SRAM capacity per slot.
            // TODO(rusty-bends-overhaul): enlarging the slot pitch cannot change the grid or any active coordinate.
            && (out.size[1] == nblk * 32
                || (INPUTS == 4 && q_sel >= 0
                    && crate::engine::lbf16::stream::is_sram_span(out.buffer)
                    && out.size[1] > nblk * 32
                    && (u64::from(out.size[0]) * u64::from(out.size[1]) * 2)
                        .checked_mul(u64::from(out.size[2])) == Some(out.buffer.bytes())))
            && out.size[3] == expect_p_out
            && t[0].size[0] == 256
            && t[0].size[1] == nblk * 16
            && t[0].size[2] == tiles
            && t[1].size[0] == 256
            && t[1].size[1] == nblk * 16
            && t[1].size[2] == tiles,
    )?;
    if INPUTS == 4 {
        require(t[3].size[0] >= u)?;
    }
    Ok(())
}

/// `mxfp4_deq_w1_live`: walks 3D `{ti: tiles_p, u: U, b: nblk}`.
pub(super) fn validate_deq_w1_live(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<5>(t, scalars, space)?;
    let scales = &t[2];
    let who = &t[3];
    let exp_meta = &t[4];
    let out = &t[5];
    let nblk = scales.size[1];
    let total_tiles = scales.size[2];
    let p_packed = scalars[0];
    let p = p_packed & 0xFFFF;
    // kernel mode: mxfp4_deq_live_gaudi2.c: q_sel = (int)((u_packed >> 16) & 0x3FFFu) - 1
    // kernel mode: mxfp4_deq_live_gaudi2.c: fast_normal = (int)((u_packed >> 30) & 1u)
    // kernel mode: mxfp4_deq_live_gaudi2.c: mme_zero = (int)((u_packed >> 31) & 1u)
    let q_sel = ((p_packed >> 16) & 0x3FFF) as i32 - 1;
    require((p_packed & MXFP4_MME_ZERO_FLAG) == 0 || (p_packed & MXFP4_FAST_NORMAL_FLAG) != 0)?;
    require(p > 0 && nblk > 0 && total_tiles > 0 && q_sel < p as i32)?;
    let n_piece = out.size[0];
    require(n_piece > 0 && n_piece % 256 == 0)?;
    let tp = n_piece / 256;
    let expect_g0 = if q_sel >= 0 { tp } else { tp * p };
    let expect_p_out = if q_sel >= 0 { 1 } else { p };
    let u = out.size[2];
    require(
        u > 0
            && space.grid == [expect_g0, u, nblk, 1, 1]
            && out.size[1] == nblk * 32
            && out.size[3] == expect_p_out
            && t[0].size[0] == 256
            && t[0].size[1] == nblk * 16
            && t[1].size[0] == 256
            && t[1].size[1] == nblk * 16
            && scales.size[0] == 256
            && who.size[0] >= u
            && exp_meta.size[0] == 4
            && exp_meta.size[1] > 0,
    )
}

/// `mxfp4_deq_w2_live`: walks 3D `{ti: tiles_p, u: U, b: nblk_orig}`.
pub(super) fn validate_deq_w2_live(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<6>(t, scalars, space)?;
    let scales = &t[2];
    let who = &t[3];
    let exp_meta = &t[4];
    let blk_off = &t[5];
    let out = &t[6];
    let nblk = scales.size[1];
    let tiles = scales.size[2];
    let e = scales.size[3];
    let p_packed = scalars[0];
    let p = p_packed & 0xFFFF;
    let q_sel = ((p_packed >> 16) & 0x3FFF) as i32 - 1;
    require((p_packed & MXFP4_MME_ZERO_FLAG) == 0 || (p_packed & MXFP4_FAST_NORMAL_FLAG) != 0)?;
    require(p > 0 && tiles > 0 && tiles % p == 0 && nblk > 0 && e > 0 && q_sel < p as i32)?;
    let tp = tiles / p;
    let expect_g0 = if q_sel >= 0 { tp } else { tiles };
    let expect_p_out = if q_sel >= 0 { 1 } else { p };
    let u = out.size[2];
    let d_exp_live = out.size[1];
    require(
        u > 0
            && d_exp_live > 0
            && d_exp_live % 256 == 0
            && d_exp_live <= nblk * 32
            && space.grid == [expect_g0, u, nblk, 1, 1]
            && out.size[0] == tp * 256
            && out.size[3] == expect_p_out
            && t[0].size[0] == 256
            && t[0].size[1] > 0
            && t[1].size[0] == 256
            && t[1].size[1] == t[0].size[1]
            && scales.size[0] == 256
            && who.size[0] >= u
            && exp_meta.size == [4, e, 1, 1, 1]
            && blk_off.size == [nblk + 1, e, 1, 1, 1],
    )
}

/// `mxfp4_mv_w1`: walks 1D `{NT * M}`.
pub(super) fn validate_mv_w1(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    structural::<5>(t, scalars, space)?;
    let nt = scalars[0];
    let m = scalars[1];
    // kernel mode: mxfp4_mv_gaudi2.c: fast_normal = (KT_packed >> 30) & 1
    let kt = scalars[2] & 0x3FFF_FFFF;
    let grid0 = nt.checked_mul(m).ok_or(PacketError::Job)?;
    require(
        nt > 0
            && m > 0
            && kt > 0
            && space.grid == [grid0, 1, 1, 1, 1]
            && t[4].size[2] == nt
            && t[5].size[0] == nt * 256
            && t[5].size[2] == t[0].size[1]
            && t[0].size[0] == t[4].size[1] * 32
            && t[1].size[0] >= 1 + 5 * kt,
    )
}

/// `mxfp4_mv_w2`: walks 1D `{NT * M}`.
pub(super) fn validate_mv_w2(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    structural::<5>(t, scalars, space)?;
    let nt = scalars[0];
    let m = scalars[1];
    let kt = scalars[2] & 0x3FFF_FFFF;
    let grid0 = nt.checked_mul(m).ok_or(PacketError::Job)?;
    require(
        nt > 0
            && m > 0
            && kt > 0
            && space.grid == [grid0, 1, 1, 1, 1]
            && t[4].size[2] == nt
            && t[5].size[0] == nt * 256
            && t[5].size[1] == t[0].size[1]
            && t[5].size[2] == t[0].size[2]
            && t[0].size[0] == t[4].size[1] * 32
            && t[1].size[0] >= 1 + 5 * kt,
    )
}

/// `nc_route`: walks 1D `{T}`.
pub(super) fn validate_nc_route(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    structural::<2>(t, scalars, space)?;
    // kernel mode: nc_route_gaudi2.c: bias_on_logits = flags & 1
    let k = scalars[0];
    let e = t[0].size[0];
    let rows = t[0].size[1];
    require(
        e > 0
            && e % 64 == 0
            && k > 0
            && k <= 12
            && rows > 0
            && t[1].size[0] == e
            && t[2].size[0] == k
            && t[2].size[1] == rows
            && t[3].size[0] == k
            && t[3].size[1] == rows
            && space.grid == [rows, 1, 1, 1, 1],
    )
}

/// `nc_route_p`: walks 1D `{1}` (`T == 1` fused router + plan).
pub(super) fn validate_nc_route_p(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<2>(t, scalars, space)?;
    let k = scalars[0];
    let e = t[0].size[0];
    require(
        e > 0
            && e % 64 == 0
            && k > 0
            && k <= 12
            && t[0].size[1] == 1
            && t[1].size[0] == e
            && t[2].size[0] >= 1 + 5 * k
            && t[3].size[0] == k
            && t[3].size[1] == 1
            && space.grid == [1, 1, 1, 1, 1],
    )
}

/// `nc_relu2`: walks 2D `{N / 128, T}`.
pub(super) fn validate_nc_relu2(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    structural::<1>(t, scalars, space)?;
    let n = t[0].size[0];
    let rows = t[0].size[1];
    // TODO(rusty-bends-overhaul): copy only the diagonal of complete pairs of four-row slots.
    // kernel mode: nc_relu2_gaudi2.c: if (get_dim_size(x, 0) == 2 * width)
    if t[0].size != t[1].size {
        let width = t[1].size[0];
        return require(scalars == [4] && width > 0 && width.is_multiple_of(128)
            && width.checked_mul(2) == Some(n) && rows > 0 && rows.is_multiple_of(8)
            && t[0].size == [n, rows, 1, 1, 1] && t[1].size == [width, rows, 1, 1, 1]
            && space.grid == [width / 128, rows, 1, 1, 1]);
    }
    require(
        n > 0
            && n % 128 == 0
            && rows > 0
            && t[1].size == t[0].size
            && space.grid == [n / 128, rows, 1, 1, 1],
    )
}

/// `nc_wres_init`: walks 2D `{H / 128, T}`.
pub(super) fn validate_nc_wres_init(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<1>(t, scalars, space)?;
    let h = t[0].size[0];
    let rows = t[0].size[1];
    let s = t[1].size[1];
    require(
        h > 0
            && h % 128 == 0
            && s > 0
            && rows > 0
            && t[1].size[0] == h
            && t[1].size[2] == rows
            && space.grid == [h / 128, rows, 1, 1, 1],
    )
}

/// `nc_wres_read_norm`: walks 1D `{T}` (loops over `0..H/128` internally).
pub(super) fn validate_nc_wres_read_norm(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<3>(t, scalars, space)?;
    let h = t[0].size[0];
    let s = t[0].size[1];
    let rows = t[0].size[2];
    require(
        h > 0
            && h % 128 == 0
            && s > 0
            && s <= 8
            && rows > 0
            && t[1].size[0] == s
            && t[2].size[0] == h
            && t[3].size[0] == h
            && t[3].size[1] == rows
            && space.grid == [rows, 1, 1, 1, 1],
    )
}

/// `nc_wres_write` (`EXTRA=false`) / `nc_wres_write2` (`EXTRA=true`): walks 2D `{H / 128, T}`.
pub(super) fn validate_nc_wres_write<const EXTRA: bool>(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    if EXTRA {
        structural::<5>(t, scalars, space)?;
    } else {
        structural::<4>(t, scalars, space)?;
    }
    let h = t[0].size[0];
    let s = t[0].size[1];
    let rows = t[0].size[2];
    let (wl_i, rl_i, out_i) = if EXTRA { (3, 4, 5) } else { (2, 3, 4) };
    let extra_ok = !EXTRA || (t[2].size[0] == h && t[2].size[1] == rows);
    require(
        h > 0
            && h % 128 == 0
            && s > 0
            && s <= 8
            && rows > 0
            && t[1].size[0] == h
            && t[1].size[1] == rows
            && extra_ok
            && t[wl_i].size[0] == s
            && t[rl_i].size[0] == s
            && t[out_i].size == t[0].size
            && space.grid == [h / 128, rows, 1, 1, 1],
    )
}

/// `ik_w4_plan`: single-point 1D `{1}`.
pub(super) fn validate_ik_w4_plan(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<1>(t, scalars, space)?;
    let k = scalars[0];
    let rows = scalars[1];
    let e = scalars[2];
    let kt = k.checked_mul(rows).ok_or(PacketError::Job)?;
    require(
        k > 0
            && k <= 12
            && rows > 0
            && e > 0
            && e <= 512
            && t[0].size[0] == k
            && t[0].size[1] == rows
            && t[1].size[0] >= 1 + 5 * kt
            && space.grid == [1, 1, 1, 1, 1],
    )
}

/// `ik_w4_comb`: walks 2D `{H / 128, T}`.
pub(super) fn validate_ik_w4_comb(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<2>(t, scalars, space)?;
    let k = scalars[0];
    let h = t[0].size[0];
    let rows = t[0].size[2];
    require(
        h > 0
            && h % 128 == 0
            && k > 0
            && k <= 12
            && rows > 0
            && t[0].size[1] == k
            && t[1].size[0] == k
            && t[1].size[1] == rows
            && t[2].size[0] == h
            && t[2].size[1] == rows
            && space.grid == [h / 128, rows, 1, 1, 1],
    )
}

/// `ga_rmsnorm`: walks 1D `{T}`.
pub(super) fn validate_ga_rmsnorm(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<2>(t, scalars, space)?;
    let h = t[0].size[0];
    let rows = t[0].size[1];
    require(
        h > 0
            && h % 128 == 0
            && rows > 0
            && t[1].size[0] == h
            && t[2].size == t[0].size
            && space.grid == [rows, 1, 1, 1, 1],
    )
}

/// `nc_wres_read_norm_fp8`: walks 1D `{T}`.
pub(super) fn validate_nc_wres_read_norm_fp8(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<3>(t, scalars, space)?;
    let h = t[0].size[0];
    let s = t[0].size[1];
    let rows = t[0].size[2];
    require(
        h > 0
            && h % 256 == 0
            && s > 0
            && s <= 8
            && rows > 0
            && t[1].size[0] == s
            && t[2].size[0] == h
            && t[3].size[0] == h
            && t[3].size[1] == rows
            && t[4].size[0] == 64
            && t[4].size[1] == rows
            && space.grid == [rows, 1, 1, 1, 1],
    )
}

/// `nc_relu2_fp8`: walks 1D `{T}`.
pub(super) fn validate_nc_relu2_fp8(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<3>(t, scalars, space)?;
    let n = t[0].size[0];
    let rows = t[0].size[1];
    require(
        n > 0
            && n % 256 == 0
            && rows > 0
            && t[1].size[0] == n
            && t[2].size[0] == 64
            && t[2].size[1] == rows
            && t[3].size == t[0].size
            && t[4].size[0] == 64
            && t[4].size[1] == rows
            && space.grid == [rows, 1, 1, 1, 1],
    )
}

/// `nc_wres_write_s` (`EXTRA=false`) / `nc_wres_write2_s` (`EXTRA=true`): walks 2D `{H / 128, T}`.
pub(super) fn validate_nc_wres_write_s<const EXTRA: bool>(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    if EXTRA {
        structural::<7>(t, scalars, space)?;
    } else {
        structural::<6>(t, scalars, space)?;
    }
    let h = t[0].size[0];
    let s = t[0].size[1];
    let rows = t[0].size[2];
    let (sw_i, sa_i, wl_i, rl_i, out_i) = if EXTRA { (3, 4, 5, 6, 7) } else { (2, 3, 4, 5, 6) };
    let extra_ok = !EXTRA || (t[2].size[0] == h && t[2].size[1] == rows);
    require(
        h > 0
            && h % 128 == 0
            && s > 0
            && s <= 8
            && rows > 0
            && t[1].size[0] == h
            && t[1].size[1] == rows
            && extra_ok
            && t[sw_i].size[0] == h
            && t[sa_i].size[0] == 64
            && t[sa_i].size[1] == rows
            && t[wl_i].size[0] == s
            && t[rl_i].size[0] == s
            && t[out_i].size == t[0].size
            && space.grid == [h / 128, rows, 1, 1, 1],
    )
}

/// `nc_relu2_p2`: joins two `{N/2, T}` BF16 halves into `{N, T}`, walks 2D `{N / 128, T}`.
pub(super) fn validate_nc_relu2_p2(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<2>(t, scalars, space)?;
    let half = t[0].size[0];
    let rows = t[0].size[1];
    let n = half.checked_mul(2).ok_or(PacketError::Job)?;
    require(
        half > 0
            && half % 128 == 0
            && rows > 0
            && t[1].size == [half, rows, 1, 1, 1]
            && t[2].size == [n, rows, 1, 1, 1]
            && space.grid == [n / 128, rows, 1, 1, 1],
    )
}

/// `nc_bf16_to_fp8_row`: dynamic per-row BF16 `[K, T]` -> FP8-143 `[K, T]` + power-of-two FP32
/// `row_scale [64, T]`, walking 1D `{T}` with `K % 128 == 0` and 0 scalars.
// TODO(rusty-bends-overhaul): every admitted nc_bf16_to_fp8_row launch has aligned non-overlapping
// outputs, `K > 0 && K % 128 == 0`, `rows > 0`, `[64, rows]` row scales, 0 scalars, and covers
// rows `0..rows` exactly once across 1..=24 TPC cores.
pub(super) fn validate_nc_bf16_to_fp8_row(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<1>(t, scalars, space)?;
    let [x, out_fp8, row_scale] = t else {
        return Err(PacketError::Job);
    };
    let k = x.size[0];
    let rows = x.size[1];
    require(
        scalars.is_empty()
            && k > 0
            && k.is_multiple_of(128)
            && rows > 0
            && x.size[2..] == [1, 1, 1]
            && out_fp8.size == x.size
            && row_scale.size == [64, rows, 1, 1, 1]
            && space.grid == [rows, 1, 1, 1, 1],
    )
}

/// `nc_fp8_descale_bf16`: single-pass `bf16(f32(raw[n, r]) * f32(weight_scale[n]) * row_scale[0, r])`
/// for `raw [N, T]` BF16, `weight_scale [N]` BF16, `row_scale [64, T]` FP32 -> `out [N, T]` BF16,
/// walking 2D `{N / 128, T}` with `N % 128 == 0` and 0 scalars.
// TODO(rusty-bends-overhaul): every admitted nc_fp8_descale_bf16 launch has aligned non-overlapping
// output, `N > 0 && N % 128 == 0`, `rows > 0`, `[N]` weight scales, `[64, rows]` row scales, 0
// scalars, and covers `[N / 128, rows]` exactly once across 1..=24 TPC cores.
pub(super) fn validate_nc_fp8_descale_bf16(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<3>(t, scalars, space)?;
    let [raw, weight_scale, row_scale, out] = t else {
        return Err(PacketError::Job);
    };
    let n = raw.size[0];
    let rows = raw.size[1];
    require(
        scalars.is_empty()
            && n > 0
            && n.is_multiple_of(128)
            && rows > 0
            && raw.size[2..] == [1, 1, 1]
            && weight_scale.size == [n, 1, 1, 1, 1]
            && row_scale.size == [64, rows, 1, 1, 1]
            && out.size == raw.size
            && space.grid == [n / 128, rows, 1, 1, 1],
    )
}
