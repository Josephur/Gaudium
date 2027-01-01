//! What a launch must hold: the kernels of the second expert path.
use super::*;

// TODO(proof #1217): the wave reads only declared slots and every source and bank line fits signed indexing.
pub(super) fn validate_v2_copy<const W2: bool>(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<2>(t, scalars, space)?;
    let [start, shape, total] = *scalars else { return Err(PacketError::Job) };
    let (lo, hi) = (shape & 0xffff, shape >> 16);
    let (lat, tiles) = if W2 { (lo * 256, hi) } else { (hi, lo) };
    let width = space.grid[1];
    let slots = t[1].size[1];
    let src = lat.checked_mul(total).ok_or(PacketError::Job)?;
    let dst = lat.checked_mul(tiles).and_then(|v| v.checked_mul(width)).ok_or(PacketError::Job)?;
    let grid = if W2 { [tiles, width, 8, 1, 1] } else { [lat / 32, width, 1, 1, 1] };
    require(
        lat > 0 && lat % 256 == 0 && lat <= u16::MAX as u32
            && (1..=32).contains(&tiles) && total >= tiles
            && width > 0 && start.checked_add(width).is_some_and(|end| end <= slots)
            && src <= i32::MAX as u32 / 64 && dst <= i32::MAX as u32 / 256
            && t[0].size == [64, src, 1, 1, 1]
            && t[1].size == [4, slots, 1, 1, 1]
            && t[2].size == [256, dst, 1, 1, 1]
            && space.grid == grid,
    )
}

/// `v2_mxfp4_deq_fp8`: walks 3D `{lt: tiles_w1_max, u: W, b: nblk}` driven by compact `slot_meta`.
pub(super) fn validate_v2_deq_fp8_w1(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<4>(t, scalars, space)?;
    let w0_slot = scalars[0];
    let tiles_w1_max = scalars[1];
    let nblk = t[2].size[1];
    let total_tiles = t[2].size[2];
    let n_slots = t[3].size[1];
    let bank_lines = t[4].size[1];
    let d_lat = t[0].size[1].checked_mul(2).ok_or(PacketError::Job)?;
    let w = space.grid[1];
    let need_lines = w
        .checked_mul(d_lat)
        .and_then(|v| v.checked_mul(tiles_w1_max))
        .ok_or(PacketError::Job)?;
    require(
        nblk > 0
            && total_tiles > 0
            && tiles_w1_max > 0
            && w > 0
            && w0_slot.checked_add(w).is_some_and(|end| end <= n_slots)
            && bank_lines >= need_lines
            && t[0].size[0] == 256
            && t[0].size[1] == nblk * 16
            && t[1].size[0] == 256
            && t[1].size[1] == nblk * 16
            && t[2].size[0] == 256
            && t[3].size == [4, n_slots, 1, 1, 1]
            && t[4].size[0] == 256
            && space.grid == [tiles_w1_max, w, nblk, 1, 1],
    )
}

/// `v2_mxfp4_deq_fp8_w2`: walks 3D `{tq: tiles2, u: W, ch: n_chunks}` driven by compact `slot_meta`.
pub(super) fn validate_v2_deq_fp8_w2(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<5>(t, scalars, space)?;
    let w0_slot = scalars[0];
    let k_pad = scalars[1] & 0xFFFF;
    let ch_shift = scalars[1] >> 16;
    if ch_shift > 3 || k_pad == 0 || k_pad > 8192 || k_pad % 256 != 0 {
        return Err(PacketError::Job);
    }
    let n_chunks = 1u32 << ch_shift;
    let nblk = t[2].size[1];
    let tiles2 = t[2].size[2];
    let e = t[2].size[3];
    let n_slots = t[4].size[1];
    let bank_lines = t[5].size[1];
    let w = space.grid[1];
    let need_lines = w
        .checked_mul(k_pad)
        .and_then(|v| v.checked_mul(tiles2))
        .ok_or(PacketError::Job)?;
    require(
        nblk > 0
            && nblk % (4 * n_chunks) == 0
            && tiles2 > 0
            && e > 0
            && w > 0
            && w0_slot.checked_add(w).is_some_and(|end| end <= n_slots)
            && bank_lines >= need_lines
            && t[0].size[0] == 256
            && t[0].size[2] == tiles2
            && t[1].size[0] == 256
            && t[1].size[2] == tiles2
            && t[2].size[0] == 256
            && t[3].size == [nblk / 4 + n_chunks, e, 1, 1, 1]
            && t[4].size == [4, n_slots, 1, 1, 1]
            && t[5].size[0] == 256
            && space.grid == [tiles2, w, n_chunks, 1, 1],
    )
}

/// `v2_split_2row`: walks 2D `{lane: g_stride, blk: ceil(M_out / g_stride)}`.
// TODO(proof #1217): h_shift <= 6 (H <= 64) matches 7-bit used field in v2_act_ops_gaudi2.c.
pub(super) fn validate_v2_split_2row(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<3>(t, scalars, space)?;
    let k = t[0].size[0];
    let m_out = t[1].size[0];
    let n_slots = t[2].size[1];
    let h_shift = scalars[0] & 0xFF;
    let g_stride = (scalars[0] >> 8) & 0xFFFF;
    if h_shift > 6 || g_stride == 0 {
        return Err(PacketError::Job);
    }
    let h = 1u32 << h_shift;
    let Some(two_m) = m_out.checked_mul(2) else {
        return Err(PacketError::Job);
    };
    require(
        k > 0
            && k % 256 == 0
            && k <= 4096
            && t[0].size[1] > 0
            && m_out > 0
            && n_slots.checked_mul(h) == Some(m_out)
            && t[2].size == [4, n_slots, 1, 1, 1]
            && t[3].size == [k, two_m, 1, 1, 1]
            && t[4].size == [64, m_out, 1, 1, 1]
            && space.grid == [g_stride, m_out.div_ceil(g_stride), 1, 1, 1],
    )
}

/// `v2_relu2_split`: walks 2D `{lane: g_stride, blk: ceil(M_this / g_stride)}`.
// TODO(proof #1217): h_shift <= 6 (H <= 64) matches 7-bit used field in v2_act_ops_gaudi2.c.
pub(super) fn validate_v2_relu2_split(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<4>(t, scalars, space)?;
    let s0_chunk = scalars[1];
    let h_shift = scalars[2] & 0xFF;
    let g_stride = (scalars[2] >> 8) & 0xFF;
    let d_exp_live = scalars[2] >> 16;
    if h_shift > 6 || g_stride == 0 || d_exp_live == 0 || d_exp_live > 8192 || d_exp_live % 256 != 0 {
        return Err(PacketError::Job);
    }
    let h = 1u32 << h_shift;
    let m_this = t[2].size[1];
    let n_slots = t[3].size[1];
    require(
        m_this > 0
            && m_this % h == 0
            && s0_chunk.checked_add(m_this / h).is_some_and(|end| end <= n_slots)
            && t[0].size == [64, 2 * m_this * (d_exp_live / 64), 1, 1, 1]
            && t[1].size[0] == 256
            && t[1].size[1] > 0
            && t[2].size == [64, m_this, 1, 1, 1]
            && t[3].size == [4, n_slots, 1, 1, 1]
            && t[4].size == [256, 2 * m_this * (d_exp_live / 256), 1, 1, 1]
            && t[5].size == [64, m_this, 1, 1, 1]
            && space.grid == [g_stride, m_this.div_ceil(g_stride), 1, 1, 1],
    )
}

/// `v2_comb_2row`: walks 2D `{c128: d_lat / 128, t: T}` with exact FP32 w2 overflow residual.
pub(super) fn validate_v2_comb_2row(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<9>(t, scalars, space)?;
    let d_lat = t[9].size[0];
    let rows = t[9].size[1];
    let top_k = t[4].size[0];
    let e = t[1].size[1];
    let n_ovf = t[7].size[1];
    let a2_vecs_per_row = scalars[0] >> 1;
    let has_ovf = scalars[0] & 1;
    let m_tot = t[2].size[1];
    let need_a2_vecs = if has_ovf != 0 {
        2u32.checked_mul(m_tot)
            .and_then(|v| v.checked_mul(a2_vecs_per_row))
            .ok_or(PacketError::Job)?
    } else {
        1
    };
    require(
        d_lat > 0
            && d_lat % 128 == 0
            && rows > 0
            && top_k > 0
            && top_k <= 16
            && e > 0
            && n_ovf > 0
            && a2_vecs_per_row > 0
            && t[0].size[0] == 64
            && t[0].size[1] > 0
            && t[1].size == [d_lat, e, 1, 1, 1]
            && t[2].size[0] == 64
            && m_tot > 0
            && t[3].size == [4, top_k, rows, 1, 1]
            && t[4].size == [top_k, rows, 1, 1, 1]
            && t[5].size[0] == 256
            && t[5].size[1] >= need_a2_vecs
            && t[6].size == [2, d_lat / 128, e, 1, 1]
            && t[7].size == [4, n_ovf, 1, 1, 1]
            && t[8].size == [64, n_ovf, 1, 1, 1]
            && space.grid == [d_lat / 128, rows, 1, 1, 1],
    )
}

/// `v2_route_plan`: walks 1D `{1}`, enforcing exact worst-case slot-capacity proof before launch.
// TODO(proof #1217): n_slots <= 2048 matches V2_MAX_SLOTS in v2_route_plan_gaudi2.c (14 KiB SLM <= 16 KiB) and m_tot = n_slots * H keeps all pooled tensor views <= i32::MAX bytes.
pub(super) fn validate_v2_route_plan(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<3>(t, scalars, space)?;
    let k = t[0].size[0];
    let rows = t[0].size[1];
    let e = t[2].size[1];
    let h_shift = scalars[0] & 0xFF;
    let d_lat = scalars[0] >> 16;
    let n_slots = scalars[1];
    if h_shift > 6 || n_slots == 0 || n_slots > 2048 {
        return Err(PacketError::Job);
    }
    let h = 1u32 << h_shift;
    let m_tot = n_slots.checked_mul(h).ok_or(PacketError::Job)?;
    let kt = k.checked_mul(rows).ok_or(PacketError::Job)?;
    let u_max = e.min(kt);
    let min_slots = if h >= rows { u_max } else { u_max + (kt - u_max) / h };
    require(
        k > 0
            && k <= 16
            && rows > 0
            && e > 0
            && e <= 512
            && n_slots >= min_slots
            && d_lat > 0
            && d_lat % 256 == 0
            && t[1].size == [k, rows, 1, 1, 1]
            && t[2].size == [4, e, 1, 1, 1]
            && t[3].size == [m_tot, 1, 1, 1, 1]
            && t[4].size == [4, k, rows, 1, 1]
            && t[5].size == [k, rows, 1, 1, 1]
            && t[6].size == [4, n_slots, 1, 1, 1]
            && space.grid == [1, 1, 1, 1, 1],
    )
}

/// `v2_plan_count`: walks 1D `{G}`, emitting per-core histograms and ascending `rw_sorted`.
pub(super) fn validate_v2_plan_count(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<2>(t, scalars, space)?;
    let k = t[0].size[0];
    let rows = t[0].size[1];
    let e = t[2].size[0];
    let g = t[2].size[1];
    let t_per_g = scalars[0];
    require(
        k > 0
            && k <= 16
            && rows > 0
            && e > 0
            && e <= 512
            && e % 64 == 0
            && g > 0
            && g <= 24
            && t_per_g > 0
            && t_per_g.checked_mul(g).is_some_and(|cov| cov >= rows)
            && t[1].size == [k, rows, 1, 1, 1]
            && t[3].size == [k, rows, 1, 1, 1]
            && space.grid == [g, 1, 1, 1, 1],
    )
}

/// `v2_plan_place`: walks 1D `{G}`, enforcing exact worst-case slot-capacity proof before launch.
// TODO(proof #1217): n_slots <= 2048 matches V2_MAX_SLOTS in v2_route_plan_gaudi2.c (14 KiB SLM <= 16 KiB), t_per_g and s_per_g fit u16, and all pooled tensor views fit signed 32-bit indexing.
pub(super) fn validate_v2_plan_place(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<3>(t, scalars, space)?;
    let k = t[0].size[0];
    let rows = t[0].size[1];
    let e = t[1].size[1];
    let g_plus_1 = t[2].size[1];
    if g_plus_1 < 2 {
        return Err(PacketError::Job);
    }
    let g = g_plus_1 - 1;
    let h_shift = scalars[0] & 0xFF;
    let d_lat = scalars[0] >> 16;
    let n_slots = scalars[1];
    let t_per_g = scalars[2] & 0xFFFF;
    let s_per_g = scalars[2] >> 16;
    if h_shift > 6 || n_slots == 0 || n_slots > 2048 || g > 24 || t_per_g == 0 || s_per_g == 0 {
        return Err(PacketError::Job);
    }
    let h = 1u32 << h_shift;
    let m_tot = n_slots.checked_mul(h).ok_or(PacketError::Job)?;
    let kt = k.checked_mul(rows).ok_or(PacketError::Job)?;
    let u_max = e.min(kt);
    let min_slots = if h >= rows { u_max } else { u_max + (kt - u_max) / h };
    require(
        k > 0
            && k <= 16
            && rows > 0
            && e > 0
            && e <= 512
            && e % 64 == 0
            && n_slots >= min_slots
            && d_lat > 0
            && d_lat % 256 == 0
            && t_per_g.checked_mul(g).is_some_and(|cov| cov >= rows)
            && s_per_g.checked_mul(g).is_some_and(|cov| cov >= n_slots)
            && t[1].size == [4, e, 1, 1, 1]
            && t[2].size == [e, g + 1, 1, 1, 1]
            && t[3].size == [m_tot, 1, 1, 1, 1]
            && t[4].size == [4, k, rows, 1, 1]
            && t[5].size == [4, n_slots, 1, 1, 1]
            && space.grid == [g, 1, 1, 1, 1],
    )
}

fn validate_v2_route_words_tail(
    route_words: &Tensor,
    n_slots: u32,
    pack_wc: u32,
) -> Result<(), PacketError> {
    let w_exp = pack_wc & 0xFF;
    let c_waves = (pack_wc >> 8) & 0xFFF;
    let w1_cols = (pack_wc >> 20) & 0x3F;
    let w2_cols = (pack_wc >> 26) & 0x3F;
    if !(1..=6).contains(&w_exp)
        || c_waves == 0
        || w1_cols == 0
        || w2_cols == 0
        || n_slots == 0
        || !n_slots.is_multiple_of(w_exp)
    {
        return Err(PacketError::Job);
    }
    let n_waves = n_slots / w_exp;
    let need_words =
        crate::decisions::v2_moe_chunk_route_words(n_waves, w_exp, w1_cols, w2_cols)
            .ok_or(PacketError::Job)?;
    require(c_waves <= n_waves && route_words.size == [need_words, 1, 1, 1, 1])
}

/// `v2_route_plan_r`: [`validate_v2_route_plan`] plus `CompactTrain` route-word output bounds.
pub(super) fn validate_v2_route_plan_r(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    if t.len() != 8 || scalars.len() != 3 {
        return Err(PacketError::Job);
    }
    structural::<3>(t, scalars, space)?;
    validate_v2_route_plan(&t[..7], &scalars[..2], space)?;
    validate_v2_route_words_tail(&t[7], scalars[1], scalars[2])
}

/// `v2_plan_place_r`: [`validate_v2_plan_place`] plus `CompactTrain` route-word output bounds.
pub(super) fn validate_v2_plan_place_r(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    if t.len() != 7 || scalars.len() != 4 {
        return Err(PacketError::Job);
    }
    structural::<3>(t, scalars, space)?;
    validate_v2_plan_place(&t[..6], &scalars[..3], space)?;
    validate_v2_route_words_tail(&t[6], scalars[1], scalars[3])
}
