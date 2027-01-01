//! Whether a request gets ghost drafts, and which of the shown drafts a step kept.
//!
//! Counts are tokens. `k` = the drafts the step verifies, `cap` = the drafts it may accept (the
//! gate's valid rows, else `k`), `room` = the tokens the request may still generate, `blk` = the
//! ids the step's block buffer holds (its anchor included). `shown` = the drafts shown,
//! `accepted` = the drafts the step accepted, `emitted` = the tokens it handed over (the accepted
//! drafts and the bonus token, fewer when the reply ended inside the step).

/// flag:  the server was started with ghost drafts on
/// asked: the request asks for them
/// fits:  the request's shape carries them (a streamed chat reply of one choice on an engine that
///        reports its launches)
#[inline]
pub fn ghost_on(flag: bool, asked: bool, fits: bool) -> bool {
    ((flag) && (((asked) && (fits))))
}

/// The drafts of a step that are read back and shown: rows 1 ..= ghost_rows(...) of its block. Never
/// more than the step verifies, may accept or the request may still generate, and never past the
/// block buffer.
#[inline]
pub fn ghost_rows(k: u64, cap: u64, room: u64, blk: u64) -> u64 {
    ((k).min(cap)).min((room).min((blk).saturating_sub(1_u64)))
}

/// The shown drafts that became text: accepted by the step and handed over before the reply ended.
#[inline]
pub fn ghost_solid(shown: u64, accepted: u64, emitted: u64) -> u64 {
    (shown).min((accepted).min(emitted))
}

/// The shown drafts that fade: the rest.
#[inline]
pub fn ghost_faded(shown: u64, accepted: u64, emitted: u64) -> u64 {
    (shown).saturating_sub(ghost_solid(shown, accepted, emitted))
}
