//! Two prompt tiles in flight: which half-step each runs.
//!
//! Prefill wavefront: two prompt tiles in flight.

/// Tiles of a prompt that run in pairs: today every whole pair of full tiles.
#[inline]
pub fn wave_even(n: u64) -> u64 {
    match n {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; match p {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let q = __rb_n0 - 1_u64; ((1_u64).checked_add(1_u64).expect("a number past 64 bits")).checked_add(wave_even(q)).expect("a number past 64 bits") },
    } },
    }
}

#[inline]
pub fn wave_tiles_if(full_tiles: u64, on: bool) -> u64 {
    match on {
        true => wave_even(full_tiles),
        false => 0_u64,
    }
}

/// `enabled`: the model's tile forms have two-tile recipes and the request can use them.
#[inline]
pub fn wave_tiles(full_tiles: u64, enabled: bool) -> u64 {
    wave_tiles_if(full_tiles, enabled)
}

/// Launches the lag tile of a pair trails its lead tile by.
#[inline]
pub fn wave_lag(lag: bool) -> u64 {
    match lag {
        true => 1_u64,
        false => 0_u64,
    }
}

/// Launch index of half-step `half` of the lead tile of pair `pair`; `period` = half-steps of a tile.
#[inline]
pub fn wave_base(pair: u64, half: u64, period: u64) -> u64 {
    match pair {
        0_u64 => half,
        __rb_n0 @ 1_u64..=u64::MAX => { let m = __rb_n0 - 1_u64; (wave_base(m, half, period)).checked_add(period).expect("a number past 64 bits") },
    }
}

/// Launch index of half-step `half` of a tile of pair `pair`.
#[inline]
pub fn wave_step(pair: u64, lag: bool, half: u64, period: u64) -> u64 {
    (wave_lag(lag)).checked_add(wave_base(pair, half, period)).expect("a number past 64 bits")
}

/// Buffer set of a tile (input rows, hand-over rows, ids, cursor, drafter taps): two tiles in
/// flight never share one.
#[inline]
pub fn wave_set(lag: bool) -> u64 {
    wave_lag(lag)
}
