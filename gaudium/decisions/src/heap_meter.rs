//! Which counter a freed or resized heap block is charged to.
//!
//! Heap meter ownership: which count a released block credits, and what a reallocated block is
//! charged (`src/heap_meter.rs`).
//!
//! The count itself moves only through these functions too: a charge adds a block's bytes, a
//! credit takes a released block's charge off (never below zero), a reallocation rebills the block
//! from its old charge to its new one, and a frame that ends folds its count into the enclosing
//! one. The PDF reader admits or refuses work on that count (`pdf_within`, `pdf_budget_fits`), so
//! the count must hold every byte the frame's blocks were charged. The functions that grow it are
//! total: on a count past 64 bits the caller keeps the largest count (`u64::MAX`), which every cap
//! refuses, so a hostile document can never panic the allocator. A count at the largest may have
//! overflowed, so it stays there (`meter_hold`): no later release brings it back under a cap.
//!
//! The record of the blocks is a table of slots probed one after another (linear probing), read and
//! written through raw pointers in Rust. Every index it touches and every size it takes are
//! decided here: the slot a probe starts at (`meter_slot`) and the one it visits next
//! (`meter_next`) lie inside the table, a removal moves an entry back only along its own probe run
//! (`meter_shifts`), the table grows before an insert would leave it without an empty slot
//! (`meter_room`), and the capacity it grows to has room for that insert, is larger than the old
//! one and stays within a bound (`meter_grow`). The bytes a grown table is charged are its growth
//! (`meter_table_grew`). The thread-local frames, the probe loop itself (at most one pass over the
//! table) and the peak (only reported) are allocator code in Rust.

/// Whether the frame that started with serial `start` owns a block recorded with serial
/// `serial`. `later`: a frame started inside this one is still on, with the serial `next`.
#[inline]
pub fn meter_owns(start: u64, serial: u64, later: bool, next: u64) -> bool {
    ((((start) <= (serial))) && ((((!(later))) || (((serial) < (next))))))
}

/// The charge of a block of `old` bytes charged `charge` once it is reallocated to `new` bytes:
/// what it was charged that the new size still holds, and every byte added.
#[inline]
pub fn meter_regrow(charge: u64, old: u64, new: u64) -> u64 {
    ((charge).min(new)).checked_add((new).saturating_sub(old)).expect("a number past 64 bits")
}

/// A frame's count `live` once `n` more bytes are charged to it. `None` past 64 bits.
#[inline]
pub fn meter_charge(live: u64, n: u64) -> Option<u64> {
    Some((live).checked_add(n)?)
}

/// A frame's count `live` once a released block it was charged `n` for is credited: never below
/// zero.
#[inline]
pub fn meter_credit(live: u64, n: u64) -> u64 {
    (live).saturating_sub(n)
}

#[inline]
fn meter_credit_or_none(live: u64, n: u64) -> Option<u64> {
    Some((live).saturating_sub(n))
}

/// A frame's count `live` once one of its blocks, charged `was`, is charged `now` instead (a
/// reallocation, `meter_regrow`): the growth charged, the shrinkage credited. `None` past 64 bits.
#[inline]
pub fn meter_rebill(live: u64, was: u64, now: u64) -> Option<u64> {
    Some(meter_credit_or_none(meter_charge(live, now)?, was)?)
}

/// The enclosing frame's count `outer` once the frame inside it ends with the count `inner`: the
/// blocks the inner frame kept pass to it. `None` past 64 bits.
#[inline]
pub fn meter_fold(outer: u64, inner: u64) -> Option<u64> {
    Some(meter_charge(outer, inner)?)
}

/// `meter_hold` once it is known whether `live` is below the top.
#[inline]
pub(crate) fn meter_hold_at(below: bool, live: u64, next: u64) -> u64 {
    match below {
        true => next,
        false => live,
    }
}

/// The count a frame holds once an update (a charge, a credit, a rebill or a fold) takes it from
/// `live` to `next`, `top` being the largest count the caller holds: a count that reached it may
/// have overflowed (the true count is unknown), so it stays there.
#[inline]
pub fn meter_hold(top: u64, live: u64, next: u64) -> u64 {
    meter_hold_at(((live) < (top)), live, next)
}

/// The slot a probe for the hash `h` starts at, in a table of `cap` slots.
#[inline]
pub fn meter_slot(h: u64, cap: u64) -> u64 {
    { let __a = h; let __b = cap; if __b == 0_u64 { __a } else { __a % __b } }
}

/// `meter_next` once it is known whether the slot after `i` is inside the table.
#[inline]
pub(crate) fn meter_next_at(more: bool, i: u64) -> u64 {
    match more {
        true => (i).checked_add(1_u64).expect("a number past 64 bits"),
        false => 0_u64,
    }
}

/// The slot a probe visits after slot `i` of a table of `cap` slots: the next one, and the first
/// after the last.
#[inline]
pub fn meter_next(i: u64, cap: u64) -> u64 {
    meter_next_at((((i).checked_add(1_u64).expect("a number past 64 bits")) < (cap)), i)
}

/// `meter_gap` once it is known whether `to` lies at or after `from`.
#[inline]
pub(crate) fn meter_gap_at(fwd: bool, from: u64, to: u64, cap: u64) -> u64 {
    match fwd {
        true => (to).saturating_sub(from),
        false => ((cap).saturating_sub(from)).checked_add(to).expect("a number past 64 bits"),
    }
}

/// The probe steps from slot `from` to slot `to` of a table of `cap` slots (wrapping past the last).
#[inline]
pub(crate) fn meter_gap(from: u64, to: u64, cap: u64) -> u64 {
    meter_gap_at(((from) <= (to)), from, to, cap)
}

/// Whether a removal that emptied slot `i` moves the entry found at slot `j` (whose probe starts at
/// `home`) back into it: when `i` lies on the entry's probe run from `home` to `j`.
#[inline]
pub fn meter_shifts(home: u64, i: u64, j: u64, cap: u64) -> bool {
    ((meter_gap(i, j, cap)) <= (meter_gap(home, j, cap)))
}

/// The slots a table needs before it records one more block beside the `len` it holds: those
/// blocks, and a quarter of the table left empty so probe runs stay short. `None` past 64 bits.
#[inline]
pub fn meter_need(len: u64) -> Option<u64> {
    Some(((len).checked_add(1_u64)?).checked_add((1_u64).checked_add({ let __a = (len).checked_add(1_u64)?; let __b = 3_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } })?)?)
}

/// Whether a table of `cap` slots holding `len` blocks records one more without growing first.
/// `None` past 64 bits (the caller grows, and the growth is refused).
#[inline]
pub fn meter_room(len: u64, cap: u64) -> Option<bool> {
    Some(((meter_need(len)?) <= (cap)))
}

/// The capacity a table of `cap` slots holding `len` blocks grows to: twice as many slots, at
/// least 64, and at least what it needs. `None` past 64 bits (the growth is refused).
#[inline]
pub fn meter_grow(len: u64, cap: u64) -> Option<u64> {
    Some((((cap).checked_add(cap)?).max(64_u64)).max(meter_need(len)?))
}

/// The bytes a frame is charged when the table of `old` bytes is replaced by one of `new` bytes.
#[inline]
pub fn meter_table_grew(old: u64, new: u64) -> u64 {
    (new).saturating_sub(old)
}
