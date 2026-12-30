//! Whose turn it is between the prefill of one lane and the decode steps of the others.
//!
//! Lane turns: how the lanes of one engine share the card while a prompt is prefilled.
//!
//! A prefill runs tile by tile. Between two tiles the lane loop may give the card to the lanes
//! that decode, or to another lane that prefills. This file decides:
//!   - whose turn it is (a prefill slice, a decode step, or nothing to do), so that a decoding
//!     lane steps after every slice and a prefilling lane gets its slice once the decode time it
//!     owes is paid;
//!   - the decode time owed after a slice, and what a decode step pays of it;
//!   - which prefilling lane goes first (one passed over too long, else the one with the fewest
//!     tiles left);
//!   - when a tile in flight must be drained, when a tile is a prompt's last, and when no decode
//!     step may be queued ahead.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneTurn {
    LtIdle,
    LtPrefill,
    LtDecode,
}

#[inline]
pub fn lt_is_idle(t: LaneTurn) -> bool {
    match t {
        LaneTurn::LtIdle => true,
        _ => false,
    }
}

#[inline]
pub fn lt_is_prefill(t: LaneTurn) -> bool {
    match t {
        LaneTurn::LtPrefill => true,
        _ => false,
    }
}

#[inline]
pub fn lt_is_decode(t: LaneTurn) -> bool {
    match t {
        LaneTurn::LtDecode => true,
        _ => false,
    }
}

/// The turn while lanes prefill and lanes decode: the decoding lanes step until the decode time
/// owed (`owed`) is paid, then a prefilling lane runs a slice.
#[inline]
pub fn lt_turn_shared(owed: u64) -> LaneTurn {
    match owed {
        0_u64 => LaneTurn::LtPrefill,
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; LaneTurn::LtDecode },
    }
}

/// The turn with no decode step in flight.
#[inline]
pub fn lt_turn_free(prefilling: bool, decoding: bool, owed: u64) -> LaneTurn {
    match (prefilling, decoding) {
        (false, false) => LaneTurn::LtIdle,
        (false, true) => LaneTurn::LtDecode,
        (true, false) => LaneTurn::LtPrefill,
        (true, true) => lt_turn_shared(owed),
    }
}

/// What the lane loop does next. `prefilling`: a lane has prompt tiles left; `decoding`: a lane
/// decodes; `ahead`: a decode step queued ahead is in flight (it lands before anything else);
/// `owed`: the decode time the decoding lanes are owed before the next prefill slice.
#[inline]
pub fn lt_turn(prefilling: bool, decoding: bool, ahead: bool, owed: u64) -> LaneTurn {
    match ahead {
        true => LaneTurn::LtDecode,
        false => lt_turn_free(prefilling, decoding, owed),
    }
}

/// The share of a slice of `slice` time units the decoding lanes are given: every busy lane the
/// same time (`decoding` lanes decode, `prefilling` lanes prefill).
#[inline]
pub fn lt_owed_share(slice: u64, decoding: u64, prefilling: u64) -> u64 {
    { let __a = (slice).checked_mul(decoding).expect("a number past 64 bits"); let __b = (1_u64).max(prefilling); if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

#[inline]
fn lt_owed_share_or_none(slice: u64, decoding: u64, prefilling: u64) -> Option<u64> {
    Some({ let __a = (slice).checked_mul(decoding)?; let __b = (1_u64).max(prefilling); if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// The decode time owed after a prefill slice that took `slice`: the lanes' share of it, at least
/// one unit (a decoding lane steps after every slice) and at most `cap` (a prefilling lane never
/// waits longer than that for its next slice).
#[inline]
pub fn lt_owed_after_slice(slice: u64, decoding: u64, prefilling: u64, cap: u64) -> Option<u64> {
    Some((1_u64).max((lt_owed_share_or_none((slice).min(cap), decoding, prefilling)?).min(cap)))
}

/// The decode time still owed after a decode step that took `step`: a step always pays at least
/// one unit, so the debt ends.
#[inline]
pub fn lt_owed_after_step(owed: u64, step: u64) -> u64 {
    (owed).saturating_sub((1_u64).max(step))
}

/// The slice clock after a slice at clock `c`: the lane that ran the slice is stamped with it,
/// and a lane that enters prefill is stamped with the clock as it stands.
#[inline]
pub fn lt_slice_clock(c: u64) -> u64 {
    (1_u64).checked_add(c).expect("a number past 64 bits")
}

/// Has a prefilling lane been passed over too long? `stamp`: the clock at its last slice (or at
/// its admission); `now`: the clock; `patience`: the slices of other lanes it may wait through.
#[inline]
pub fn lt_prefill_overdue(stamp: u64, now: u64, patience: u64) -> bool {
    ((patience) < ((now).saturating_sub(stamp)))
}

/// Between two lanes that are not overdue: the lane with fewer tiles left goes first (a short
/// prompt is not held behind a long one, and of two equal prompts the one that started keeps
/// going instead of both ending last); between equals, the older stamp.
#[inline]
pub fn lt_prefill_fewer(a_left: u64, a_stamp: u64, b_left: u64, b_stamp: u64) -> bool {
    ((((a_left) < (b_left))) || (((((a_left) == (b_left))) && (((a_stamp) < (b_stamp))))))
}

/// Does prefilling lane a go before prefilling lane b? An overdue lane goes before one that is
/// not (the starvation bound), and of two overdue lanes the one that waited longer.
#[inline]
pub fn lt_prefill_before(a_over: bool, b_over: bool, a_left: u64, a_stamp: u64, b_left: u64, b_stamp: u64) -> bool {
    match (a_over, b_over) {
        (true, true) => ((a_stamp) < (b_stamp)),
        (true, false) => true,
        (false, true) => false,
        (false, false) => lt_prefill_fewer(a_left, a_stamp, b_left, b_stamp),
    }
}

/// Must the prefill tile in flight be drained before the next piece of work? `in_flight`: a tile
/// is launched and not synced; `same`: the next work is the next tile of the same lane (its host
/// work overlaps the tile on the card). Everything else waits for the tile.
#[inline]
pub fn lt_drain_before(in_flight: bool, same: bool) -> bool {
    ((in_flight) && ((!(same))))
}

/// Is the next tile of a prefill of `total` tiles, `done` of them run, its last? The readout of
/// the prompt's last row and the request's first token follow it in the same slice.
#[inline]
pub fn lt_slice_last(done: u64, total: u64) -> bool {
    (((total).saturating_sub(done)) <= (1_u64))
}

/// Is queueing a decode step ahead held back? While a request waits for a lane (`waiting`), and
/// while a lane prefills (`prefilling`): its next tile must not start under a step in flight.
#[inline]
pub fn lt_ahead_held(waiting: bool, prefilling: bool) -> bool {
    ((waiting) || (prefilling))
}
