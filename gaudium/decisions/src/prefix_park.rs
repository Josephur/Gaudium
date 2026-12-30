//! Prompts parked in device memory: where a slot lies, which position is kept, and the life of a slot.
//!
//! Prefix parking: a few prompts' prefill rows kept in device memory beside the one served lane
//! (`--prefix-park-gb`, off by default; `engine/park_tier.rs`).
//!
//! A request that is about to drop a kept position of the held prompt first copies that prompt's
//! rows and the state at the position into a parking slot, device to device. A later request
//! whose prompt starts like a parked one gets the rows and the state copied back, and then runs
//! as a device hit: the same tiles, on the same rows, from the same state. Nothing here computes
//! a row.
//!
//! A slot is one extent of the parking arena:
//!   - the K/V rows of up to `cap_tiles` whole prefill tiles, one run per cache and head, the
//!     tiles of a run one after the other (`pk_piece_off`);
//!   - the recurrent state at the parked position (`pk_state_off`);
//!   - the drafter's context rings, whole (`pk_ring_off`).
//! The decisions that can break token identity or memory safety are here: where a piece lies in
//! a slot and a slot in the arena, which position is parked and when, which slot is taken,
//! which rows a copy may skip, which entry a request may be restored from, and the life of an
//! entry. How many slots a load gets is the planner's existing rule (`hbm_grant_prefix_slots`,
//! `pc_grant_checked`): the context is planned first and parking takes what is left.

/// Bytes of a slot's K/V rows: `runs` runs (one per cache and head) of `cap_tiles` tiles, a
/// tile's rows of one run being `piece` bytes.
#[inline]
pub fn pk_kv_bytes(runs: u64, cap_tiles: u64, piece: u64) -> u64 {
    ((runs).checked_mul(cap_tiles).expect("a number past 64 bits")).checked_mul(piece).expect("a number past 64 bits")
}

/// Where the recurrent state starts in a slot: after the K/V rows.
#[inline]
pub fn pk_state_off(runs: u64, cap_tiles: u64, piece: u64) -> u64 {
    pk_kv_bytes(runs, cap_tiles, piece)
}

/// Where the drafter's rings start in a slot: after the state.
#[inline]
pub fn pk_ring_off(runs: u64, cap_tiles: u64, piece: u64, state: u64) -> u64 {
    (pk_kv_bytes(runs, cap_tiles, piece)).checked_add(state).expect("a number past 64 bits")
}

/// Bytes of a slot.
#[inline]
pub fn pk_slot_bytes(runs: u64, cap_tiles: u64, piece: u64, state: u64, ring: u64) -> u64 {
    ((pk_kv_bytes(runs, cap_tiles, piece)).checked_add(state).expect("a number past 64 bits")).checked_add(ring).expect("a number past 64 bits")
}

/// The place of tile `t` of run `run` among a slot's pieces.
#[inline]
pub fn pk_piece_idx(run: u64, t: u64, cap_tiles: u64) -> u64 {
    ((run).checked_mul(cap_tiles).expect("a number past 64 bits")).checked_add(t).expect("a number past 64 bits")
}

/// Byte offset in a slot of the rows of tile `t` of run `run`.
#[inline]
pub fn pk_piece_off(run: u64, t: u64, cap_tiles: u64, piece: u64) -> u64 {
    (pk_piece_idx(run, t, cap_tiles)).checked_mul(piece).expect("a number past 64 bits")
}

/// Is `(run, t)` a piece of a slot of `runs` runs and `cap_tiles` tiles?
#[inline]
pub fn pk_piece_ok(run: u64, t: u64, runs: u64, cap_tiles: u64) -> bool {
    ((((run) < (runs))) && (((t) < (cap_tiles))))
}

/// Slots an arena of `arena` bytes holds (none when a slot has no bytes).
#[inline]
pub fn pk_slot_count(arena: u64, slot: u64) -> u64 {
    { let __a = arena; let __b = slot; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// Byte offset of slot `i` in the arena.
#[inline]
pub fn pk_slot_off(i: u64, slot: u64) -> u64 {
    (i).checked_mul(slot).expect("a number past 64 bits")
}

/// Among the held prompt's kept positions, is the one after `tiles` whole tiles the one to park,
/// with `best` tiles chosen so far? One a slot has room for, and the furthest of those.
#[inline]
pub fn pk_park_pick(tiles: u64, cap_tiles: u64, best: u64) -> bool {
    ((((tiles) <= (cap_tiles))) && (((best) < (tiles))))
}

/// Does the start of a request park the held prompt? `cap_rows`: rows the request's prompt
/// shares with it; `park_rows`: rows up to the position chosen; `parked`: a slot already holds
/// those rows and that state. Only when the K/V rows were not zeroed since they were prefilled,
/// the request drops the position, and nothing holds it yet. (An engine without parking has no
/// tier to ask.)
#[inline]
pub fn pk_must_park(rows_zeroed: bool, cap_rows: u64, park_rows: u64, parked: bool) -> bool {
    (((!(rows_zeroed))) && (((((cap_rows) < (park_rows))) && ((!(parked))))))
}

/// May a load plan a parking arena? Only an engine with one lane (several lanes keep their
/// prefixes in the lanes) that keeps at least one position to resume from.
#[inline]
pub fn pk_may_plan(lanes: u64, kept_positions: u64) -> bool {
    ((((lanes) <= (1_u64))) && (((0_u64) < (kept_positions))))
}

/// May a load plan a single-width parking arena? Requires `pk_may_plan(lanes, kept_positions)`
/// and a uniform K/V row width across all cache buffers (`uniform_rows == True`).
#[inline]
pub fn pk_may_plan_layout(lanes: u64, kept_positions: u64, uniform_rows: bool) -> bool {
    ((pk_may_plan(lanes, kept_positions)) && (uniform_rows))
}

/// Does the prompt being parked start with every row a slot's entry holds (`entry_tiles` whole
/// tiles), `shared_rows` being the rows the two prompts share? Then the slot is the same
/// conversation, further on.
#[inline]
pub fn pk_subsumes(shared_rows: u64, entry_tiles: u64, tile: u64) -> bool {
    ((entry_tiles) <= ({ let __a = shared_rows; let __b = tile; if __b == 0_u64 { 0_u64 } else { __a / __b } }))
}

#[inline]
pub fn pk_save_from(subsumed: bool, entry_tiles: u64) -> u64 {
    match subsumed {
        true => entry_tiles,
        false => 0_u64,
    }
}

#[inline]
pub fn pk_save_within(fits: bool, first: u64) -> u64 {
    match fits {
        true => first,
        false => 0_u64,
    }
}

/// First tile a save into a slot copies, when the prompt's first `park_tiles` tiles are being
/// parked: the tiles before it are the entry's own, when the entry can be read, holds no more
/// tiles than are being parked, and the prompt starts with all of its rows; else every tile.
#[inline]
pub fn pk_save_first(readable: bool, shared_rows: u64, entry_tiles: u64, tile: u64, park_tiles: u64) -> u64 {
    match readable {
        false => 0_u64,
        true => pk_save_within(((entry_tiles) <= (park_tiles)), pk_save_from(pk_subsumes(shared_rows, entry_tiles, tile), entry_tiles)),
    }
}

/// Is this slot a better one to take than the best so far? A free slot before any used one, and
/// among used ones the one read or written longest ago (`used`: its last use, a counter).
#[inline]
pub fn pk_victim_better(free: bool, used: u64, best_free: bool, best_used: u64) -> bool {
    match (free, best_free) {
        (true, true) => false,
        (true, false) => true,
        (false, true) => false,
        (false, false) => ((used) < (best_used)),
    }
}

/// May a save take this slot? Not the one the request is about to be restored from (`reserved`).
#[inline]
pub fn pk_slot_may_take(reserved: bool) -> bool {
    (!(reserved))
}

/// Is this slot a better one to park into than the best so far? One whose entry the prompt
/// continues from further on (`first`: the first tile the save would copy, `pk_save_first`)
/// before any other; among equals a free slot, then the one used longest ago
/// (`pk_victim_better`).
#[inline]
pub fn pk_slot_better(first: u64, free: bool, used: u64, best_first: u64, best_free: bool, best_used: u64) -> bool {
    ((((best_first) < (first))) || (((((first) == (best_first))) && (pk_victim_better(free, used, best_free, best_used)))))
}

/// Is this entry the one a request is restored from, with `best_rows` the furthest resume point
/// it has so far (the device's own, or another entry's)? `offer_rows`: where the entry's table
/// would resume the request's prompt; `entry_rows`: the rows the entry holds the state after.
/// Only an entry that can be read, at the one position it has a state for, and only when that
/// is further than what the request already has.
#[inline]
pub fn pk_restore_pick(readable: bool, best_rows: u64, offer_rows: u64, entry_rows: u64) -> bool {
    ((((readable) && (((offer_rows) == (entry_rows))))) && (((best_rows) < (offer_rows))))
}

/// First tile a restore copies: the whole tiles before it lie inside the `dev_shared_rows` rows
/// the device's held prompt shares with the entry's, so the device holds those rows already.
#[inline]
pub fn pk_restore_from(dev_shared_rows: u64, tile: u64, entry_tiles: u64) -> u64 {
    (entry_tiles).min({ let __a = dev_shared_rows; let __b = tile; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// Is an entry's ring image put back? Only one that exists and whose first valid row lies before
/// the resume point (an image that starts there or later holds no row the drafter may read).
#[inline]
pub fn pk_ring_use(has_image: bool, image_from: u64, resume_rows: u64) -> bool {
    ((has_image) && (((image_from) < (resume_rows))))
}

/// The position a request resumes from without the host tier: the further of what the device's
/// own table gives and what a parked entry gives. The host tier restores only what lies past it.
#[inline]
pub fn pk_offer(own_rows: u64, parked_rows: u64) -> u64 {
    (own_rows).max(parked_rows)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PkLife {
    PkFree,
    PkWriting,
    PkReady,
    PkReading,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PkEv {
    PkBeginWrite,
    PkWriteOk,
    PkWriteFail,
    PkBeginRead,
    PkReadOk,
    PkReadFail,
    PkDrop,
}

/// One step of a slot's entry. A copy into the slot starts from a free or a readable entry and
/// ends in a readable one only when the copy succeeded; a copy out of it starts and ends at a
/// readable one; any copy that failed, and a drop, leave the slot free. An event that does not
/// fit the state changes nothing.
#[inline]
pub fn pk_step(life: PkLife, ev: PkEv) -> PkLife {
    match (life, ev) {
        (PkLife::PkFree, PkEv::PkBeginWrite) => PkLife::PkWriting,
        (PkLife::PkReady, PkEv::PkBeginWrite) => PkLife::PkWriting,
        (PkLife::PkWriting, PkEv::PkWriteOk) => PkLife::PkReady,
        (PkLife::PkWriting, PkEv::PkWriteFail) => PkLife::PkFree,
        (PkLife::PkReady, PkEv::PkBeginRead) => PkLife::PkReading,
        (PkLife::PkReading, PkEv::PkReadOk) => PkLife::PkReady,
        (PkLife::PkReading, PkEv::PkReadFail) => PkLife::PkFree,
        (PkLife::PkFree, PkEv::PkDrop) => PkLife::PkFree,
        (PkLife::PkWriting, PkEv::PkDrop) => PkLife::PkFree,
        (PkLife::PkReady, PkEv::PkDrop) => PkLife::PkFree,
        (PkLife::PkReading, PkEv::PkDrop) => PkLife::PkFree,
        (st, _) => st,
    }
}

/// May a request be restored from an entry in this state?
#[inline]
pub fn pk_may_read(life: PkLife) -> bool {
    match life {
        PkLife::PkReady => true,
        _ => false,
    }
}

#[inline]
pub fn pk_is_free(life: PkLife) -> bool {
    match life {
        PkLife::PkFree => true,
        _ => false,
    }
}

#[inline]
pub fn pk_is_begin_write(ev: PkEv) -> bool {
    match ev {
        PkEv::PkBeginWrite => true,
        _ => false,
    }
}

#[inline]
pub fn pk_is_write_ok(ev: PkEv) -> bool {
    match ev {
        PkEv::PkWriteOk => true,
        _ => false,
    }
}
