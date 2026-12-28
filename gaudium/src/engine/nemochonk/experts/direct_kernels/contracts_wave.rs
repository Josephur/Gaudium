//! What a launch must hold: the wave plan kernels, the gather of expert rows and the pieces of the combine.
use super::*;

pub(super) fn check_wave_plan_scalars(
    scalars: &[u32],
    n_waves: u32,
    route_words: u32,
) -> Result<(), PacketError> {
    let e = scalars[0];
    let pack_wh = scalars[1];
    let pack_p = scalars[2];
    let w = pack_wh & 0xFF;
    let s_wave = (pack_wh >> 8) & 0xFF;
    let h_slot = (pack_wh >> 16) & 0xFF;
    let p_w1 = pack_p & 0xFF;
    let p_w2 = (pack_p >> 8) & 0xFF;
    // kernel mode: nc_wave_plan_gaudi2.c: layout_mode == 0 ? w * P_w1 : w * ptot
    let mode = (pack_p >> 16) & 0xFF;
    let ptot = p_w1.checked_add(p_w2).ok_or(PacketError::Job)?;
    let need = n_waves
        .checked_mul(s_wave)
        .and_then(|v| v.checked_mul(ptot))
        .ok_or(PacketError::Job)?;
    require(
        e > 0
            && e <= 512
            && e % 64 == 0
            && w > 0
            && w <= 32
            && s_wave >= w
            && s_wave <= 64
            && h_slot > 0
            && h_slot <= 32
            && p_w1 > 0
            && p_w2 > 0
            && mode <= 1
            && n_waves > 0
            && route_words == need,
    )
}

/// `nc_wave_plan` (`-DSINGLE`): walks 1D `{1}`.
pub(super) fn validate_nc_wave_plan(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<1>(t, scalars, space)?;
    let k = t[0].size[0];
    let rows = t[0].size[1];
    let n_waves = t[2].size[1];
    check_wave_plan_scalars(scalars, n_waves, t[3].size[0])?;
    require(
        k > 0
            && k <= 16
            && rows > 0
            && t[1].size == [k, rows, 1, 1, 1]
            && t[2].size == [32, n_waves, 1, 1, 1]
            && space.grid == [1, 1, 1, 1, 1],
    )
}

/// `nc_wave_count` (`-DCOUNT`): walks 1D `{G}`.
pub(super) fn validate_nc_wave_count(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<1>(t, scalars, space)?;
    let k = t[0].size[0];
    let rows = t[0].size[1];
    let e = t[1].size[0];
    let g = t[1].size[1];
    require(
        k > 0
            && k <= 16
            && rows > 0
            && e > 0
            && e <= 512
            && e % 64 == 0
            && g > 0
            && g <= 24
            && space.grid == [g, 1, 1, 1, 1],
    )
}

/// `nc_wave_sum` (`-DSUM`): walks 1D `{1}`.
pub(super) fn validate_nc_wave_sum(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<1>(t, scalars, space)?;
    let e = t[0].size[0];
    let g = t[0].size[1];
    require(
        e > 0
            && e <= 512
            && e % 64 == 0
            && g > 0
            && g <= 24
            && t[1].size == [e, g + 1, 1, 1, 1]
            && space.grid == [1, 1, 1, 1, 1],
    )
}

/// `nc_wave_place` (`-DPLACE`): walks 1D `{G}`.
pub(super) fn validate_nc_wave_place(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<2>(t, scalars, space)?;
    let k = t[0].size[0];
    let rows = t[0].size[1];
    let e = t[1].size[0];
    let g_plus_1 = t[1].size[1];
    let g = g_plus_1.checked_sub(1).ok_or(PacketError::Job)?;
    let n_waves = t[3].size[1];
    check_wave_plan_scalars(scalars, n_waves, t[4].size[0])?;
    require(
        k > 0
            && k <= 16
            && rows > 0
            && e == scalars[0]
            && g > 0
            && g <= 24
            && t[2].size == [k, rows, 1, 1, 1]
            && t[3].size == [32, n_waves, 1, 1, 1]
            && space.grid == [g, 1, 1, 1, 1],
    )
}

/// Reused `moe_mgather_gaudi2.o`: walks 1D `{T}`.
pub(super) fn validate_moe_mgather(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<2>(t, scalars, space)?;
    let k = scalars[0];
    let h = t[0].size[0];
    let rows = t[0].size[1];
    let pooled = t[2].size[1];
    let kt = k.checked_mul(rows).ok_or(PacketError::Job)?;
    require(
        k > 0
            && k <= 16
            && h > 0
            && h % 128 == 0
            && rows > 0
            && t[1].size == [k, rows, 1, 1, 1]
            && t[2].size == [h, pooled, 1, 1, 1]
            && pooled >= kt
            && space.grid == [rows, 1, 1, 1, 1],
    )
}

/// Reused `direct_mcomb_pieces_gaudi2.o`: walks 1D `{T}`.
pub(super) fn validate_direct_mcomb_pieces(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    structural::<3>(t, scalars, space)?;
    let k = scalars[0];
    let hp = t[0].size[0];
    let pooled = t[0].size[1];
    let p = t[0].size[2];
    let h = t[3].size[0];
    let rows = t[3].size[1];
    let kt = k.checked_mul(rows).ok_or(PacketError::Job)?;
    require(
        k > 0
            && k <= 16
            && hp > 0
            && hp % 128 == 0
            && p > 0
            && hp.checked_mul(p) == Some(h)
            && rows > 0
            && pooled >= kt
            && t[1].size == [k, rows, 1, 1, 1]
            && t[2].size == [k, rows, 1, 1, 1]
            && space.grid == [rows, 1, 1, 1, 1],
    )
}
