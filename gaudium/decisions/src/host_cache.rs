//! The prompt cache in host memory: what is saved, read, evicted and restored, and how copies are packed.
//!
//! Host-RAM tier of prefix reuse: a conversation's reusable state kept in host memory, so that it
//! outlives the two cases in which the card stops holding it (another conversation in between,
//! and the release of the card).

/// Bytes this process can still take: what the host has available, and no more than its control
/// group has left when the group has a limit.
#[inline]
pub fn hc_available(host_available: u64, has_limit: bool, limit: u64, in_use: u64) -> u64 {
    match has_limit {
        true => (host_available).min((limit).saturating_sub(in_use)),
        false => host_available,
    }
}

/// The budget of a server that names none is this share of what is available when it starts
/// (one part in ...). The cache takes memory only as prefixes are saved, and gives it back when
/// they leave.
#[inline]
pub fn hc_default_share() -> u64 {
    4_u64
}

#[inline]
pub fn hc_default_budget(available: u64) -> u64 {
    (available).min({ let __a = available; let __b = hc_default_share(); if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// What is available beside the pinned transfer buffers.
#[inline]
pub fn hc_beside_pinned(available: u64, pinned: u64) -> u64 {
    (available).saturating_sub(pinned)
}

/// Can a budget be honoured? It and the pinned transfer buffers must fit in what is available.
/// Written as pinned <= available and budget <= available - pinned, which is budget + pinned <=
/// available (`hc_fits_split`) without the sum, so no budget an operator names can overflow it.
#[inline]
pub fn hc_budget_fits(budget: u64, pinned: u64, available: u64) -> bool {
    // TODO(proof #1217): it says yes exactly when budget + pinned is at most what is available.
    #[cfg(feature = "rattle")]
    return crate::with_rattle::hc_budget_fits(budget, pinned, available);
    #[cfg(not(feature = "rattle"))]
    hc_budget_fits_in_rust(budget, pinned, available)
}

/// `hc_budget_fits` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn hc_budget_fits_in_rust(budget: u64, pinned: u64, available: u64) -> bool {
    ((((pinned) <= (available))) && (((budget) <= ((available).saturating_sub(pinned)))))
}

/// Not when it asked for a cold prefill, not on an engine that cannot resume a prefill, not from
/// an entry made by an engine of another identity (model, precision, context, tile, drafter,
/// kernels), and not from an entry that is not readable now.
#[inline]
pub fn hc_may_restore(wanted: bool, supported: bool, same_engine: bool, readable: bool) -> bool {
    ((wanted) && (((supported) && (((same_engine) && (readable))))))
}

/// `tiles`: whole tiles whose rows are complete in host memory. `upto`: the tiles the write in
/// flight is to reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcEntry {
    HcVacant,
    HcHeld(u64),
    HcWriting(u64, u64),
    HcReading(u64),
}

/// An entry with no rows is no entry.
#[inline]
pub fn hc_of_tiles(tiles: u64) -> HcEntry {
    match tiles {
        0_u64 => HcEntry::HcVacant,
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; HcEntry::HcHeld((1_u64).checked_add(p).expect("a number past 64 bits")) },
    }
}

/// Whole tiles the entry holds complete.
#[inline]
pub fn hc_tiles(e: HcEntry) -> u64 {
    match e {
        HcEntry::HcVacant => 0_u64,
        HcEntry::HcHeld(t) => t,
        HcEntry::HcWriting(t, u) => t,
        HcEntry::HcReading(t) => t,
    }
}

/// A request may restore from the entry.
#[inline]
pub fn hc_readable(e: HcEntry) -> bool {
    match e {
        HcEntry::HcVacant => false,
        HcEntry::HcHeld(t) => true,
        HcEntry::HcWriting(t, u) => false,
        HcEntry::HcReading(t) => false,
    }
}

/// A save starts to extend the entry to `upto` tiles. An entry that is being written or read is
/// left as it is.
#[inline]
pub fn hc_begin_write(e: HcEntry, upto: u64) -> HcEntry {
    match e {
        HcEntry::HcVacant => HcEntry::HcWriting(0_u64, upto),
        HcEntry::HcHeld(t) => HcEntry::HcWriting(t, upto),
        HcEntry::HcWriting(t, u) => HcEntry::HcWriting(t, u),
        HcEntry::HcReading(t) => HcEntry::HcReading(t),
    }
}

/// The save stopped with the rows of `done` whole tiles complete in host memory (all it set out
/// to copy, or fewer when a request took the card first): the entry holds what it held before
/// and what was finished, never more than the save's target.
#[inline]
pub fn hc_end_write(e: HcEntry, done: u64) -> HcEntry {
    match e {
        HcEntry::HcVacant => HcEntry::HcVacant,
        HcEntry::HcHeld(t) => HcEntry::HcHeld(t),
        HcEntry::HcWriting(t, u) => hc_of_tiles((t).max((done).min(u))),
        HcEntry::HcReading(t) => HcEntry::HcReading(t),
    }
}

/// A restore starts to read the entry.
#[inline]
pub fn hc_begin_read(e: HcEntry) -> HcEntry {
    match e {
        HcEntry::HcVacant => HcEntry::HcVacant,
        HcEntry::HcHeld(t) => HcEntry::HcReading(t),
        HcEntry::HcWriting(t, u) => HcEntry::HcWriting(t, u),
        HcEntry::HcReading(t) => HcEntry::HcReading(t),
    }
}

/// The restore finished.
#[inline]
pub fn hc_end_read(e: HcEntry) -> HcEntry {
    match e {
        HcEntry::HcVacant => HcEntry::HcVacant,
        HcEntry::HcHeld(t) => HcEntry::HcHeld(t),
        HcEntry::HcWriting(t, u) => HcEntry::HcWriting(t, u),
        HcEntry::HcReading(t) => HcEntry::HcHeld(t),
    }
}

/// A copy of the entry failed, in either direction: nothing of it may be read later.
#[inline]
pub fn hc_abort(e: HcEntry) -> HcEntry {
    match e {
        HcEntry::HcVacant => HcEntry::HcVacant,
        HcEntry::HcHeld(t) => HcEntry::HcHeld(t),
        HcEntry::HcWriting(t, u) => HcEntry::HcVacant,
        HcEntry::HcReading(t) => HcEntry::HcVacant,
    }
}

/// The prompt the entry is continued by shares only `keep` of its tiles: the rest is dropped.
#[inline]
pub fn hc_truncate(e: HcEntry, keep: u64) -> HcEntry {
    match e {
        HcEntry::HcVacant => HcEntry::HcVacant,
        HcEntry::HcHeld(t) => hc_of_tiles((t).min(keep)),
        HcEntry::HcWriting(t, u) => HcEntry::HcWriting(t, u),
        HcEntry::HcReading(t) => HcEntry::HcReading(t),
    }
}

#[inline]
pub fn hc_pins(e: HcEntry) -> u64 {
    match e {
        HcEntry::HcVacant => 0_u64,
        HcEntry::HcHeld(t) => 0_u64,
        HcEntry::HcWriting(t, u) => 0_u64,
        HcEntry::HcReading(t) => 1_u64,
    }
}

#[inline]
pub fn hc_busy(e: HcEntry) -> bool {
    match e {
        HcEntry::HcVacant => false,
        HcEntry::HcHeld(t) => false,
        HcEntry::HcWriting(t, u) => true,
        HcEntry::HcReading(t) => false,
    }
}

/// May the rows of `tiles` whole tiles be copied out of the device as rows of the held prompt?
/// Only rows a prefill wrote are: `held_rows` is the count of them.
#[inline]
pub fn hc_rows_saveable(tiles: u64, tile: u64, held_rows: u64) -> bool {
    (((tiles).checked_mul(tile).expect("a number past 64 bits")) <= (held_rows))
}

/// Copying `copy_bytes` at `copy_rate` bytes per second against prefilling `rows` rows at
/// `prefill_rate` rows per second: the copy wins when it takes less time. Both rates are
/// measured by the engine that asks.
#[inline]
pub fn hc_copy_wins(copy_bytes: u64, copy_rate: u64, rows: u64, prefill_rate: u64) -> bool {
    (((copy_bytes).checked_mul(prefill_rate).expect("a number past 64 bits")) < ((rows).checked_mul(copy_rate).expect("a number past 64 bits")))
}

/// The prompt now held on the device shares `common` whole tiles with an entry of `tiles`. It
/// continues the entry (which is then cut to the shared tiles and extended) when it shares at
/// least as much as it would drop; otherwise it gets an entry of its own and the other stays.
#[inline]
pub fn hc_continues(common: u64, tiles: u64) -> bool {
    ((((common) > (0_u64))) && ((((tiles).saturating_sub(common)) <= (common))))
}

/// Whole tiles of an entry of `entry_tiles` that a prompt sharing `shared_rows` rows with the
/// entry's prompt can keep.
#[inline]
pub fn hc_shared_tiles(shared_rows: u64, tile: u64, entry_tiles: u64) -> u64 {
    (entry_tiles).min({ let __a = shared_rows; let __b = tile; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// An entry keeps the recurrent state at no more positions than the engine keeps on the device:
/// is one over? When it is, the position nearest the start of the prompt leaves first.
#[inline]
pub fn hc_states_over(count: u64, cap: u64) -> bool {
    ((cap) < (count))
}

#[inline]
pub fn hc_state_leaves_first(a_tiles: u64, b_tiles: u64) -> bool {
    ((a_tiles) < (b_tiles))
}

/// Does entry a leave before entry b? The one used less recently.
#[inline]
pub fn hc_evict_before(a_used: u64, b_used: u64) -> bool {
    ((a_used) < (b_used))
}

/// What a save that needs `need` bytes does with `free` bytes free and `evictable` bytes in
/// entries that may leave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcRoom {
    HcFits,
    HcEvict,
    HcRefuse,
}

#[inline]
pub fn hc_room_pick(can: bool, fits: bool) -> HcRoom {
    match can {
        false => HcRoom::HcRefuse,
        true => match fits {
        true => HcRoom::HcFits,
        false => HcRoom::HcEvict,
    },
    }
}

#[inline]
pub fn hc_room(need: u64, free: u64, evictable: u64) -> HcRoom {
    hc_room_pick((((need).saturating_sub(free)) <= (evictable)), ((need) <= (free)))
}

#[inline]
pub fn hc_clean_keep_upper(lo: u64, hi: u64, w0: u64, w1: u64) -> bool {
    ((((hi).min(w0)).saturating_sub(lo)) < ((hi).saturating_sub((lo).max(w1))))
}

#[inline]
pub fn hc_clean_lo_if(upper: bool, lo: u64, w1: u64) -> u64 {
    match upper {
        true => (lo).max(w1),
        false => lo,
    }
}

#[inline]
pub fn hc_clean_hi_if(upper: bool, hi: u64, w0: u64) -> u64 {
    match upper {
        true => hi,
        false => (hi).min(w0),
    }
}

#[inline]
pub fn hc_clean_lo(lo: u64, hi: u64, w0: u64, w1: u64) -> u64 {
    hc_clean_lo_if(hc_clean_keep_upper(lo, hi, w0, w1), lo, w1)
}

#[inline]
pub fn hc_clean_hi(lo: u64, hi: u64, w0: u64, w1: u64) -> u64 {
    hc_clean_hi_if(hc_clean_keep_upper(lo, hi, w0, w1), hi, w0)
}

/// The tiles a request wrote, from the rows it wrote: `[resume, written_end)` rounded outward to
/// whole tiles.
#[inline]
pub fn hc_written_lo(resume_rows: u64, tile: u64) -> u64 {
    { let __a = resume_rows; let __b = tile; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

#[inline]
pub fn hc_written_hi(written_end: u64, tile: u64) -> u64 {
    { let __a = (written_end).checked_add((tile).saturating_sub(1_u64)).expect("a number past 64 bits"); let __b = tile; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// A copy just made the device tiles [a, b) equal an entry's (a save read them, a restore wrote
/// them). The interval [lo, hi) the entry had is joined with them when the two touch or overlap;
/// otherwise only the new tiles count (one interval is kept, and a gap is never bridged).
#[inline]
pub fn hc_clean_touch(lo: u64, hi: u64, a: u64, b: u64) -> bool {
    ((((a) <= (hi))) && (((lo) <= (b))))
}

#[inline]
pub fn hc_clean_join_lo_if(touch: bool, lo: u64, a: u64) -> u64 {
    match touch {
        true => (lo).min(a),
        false => a,
    }
}

#[inline]
pub fn hc_clean_join_hi_if(touch: bool, hi: u64, b: u64) -> u64 {
    match touch {
        true => (hi).max(b),
        false => b,
    }
}

#[inline]
pub fn hc_clean_join_lo(lo: u64, hi: u64, a: u64, b: u64) -> u64 {
    hc_clean_join_lo_if(hc_clean_touch(lo, hi, a, b), lo, a)
}

#[inline]
pub fn hc_clean_join_hi(lo: u64, hi: u64, a: u64, b: u64) -> u64 {
    hc_clean_join_hi_if(hc_clean_touch(lo, hi, a, b), hi, b)
}

/// Are the device rows of tile `t` still the entry's? Only inside the interval, and only while
/// the device is linked to that entry at all.
#[inline]
pub fn hc_tile_clean(linked: bool, t: u64, lo: u64, hi: u64) -> bool {
    ((linked) && (((((lo) <= (t))) && (((t) < (hi))))))
}

/// The save after a response runs while no request waits for the card.
#[inline]
pub fn hc_idle_may_run(waiting: u64) -> bool {
    ((waiting) == (0_u64))
}

/// Does a save copy the drafter's rings again? An entry's image stays good for every position
/// the entry had when the image was taken, so only an entry without one, or one that this save
/// gave new rows or positions, needs it.
#[inline]
pub fn hc_ring_stale(has_image: bool, grew: bool) -> bool {
    (((!(has_image))) || (grew))
}

/// May a ring image taken when its entry held `image_tiles` tiles serve a resume after
/// `resume_tiles`? Only rows of positions before the resume point matter, and the image holds the
/// prompt's rows only up to the tiles the entry had then.
#[inline]
pub fn hc_ring_serves(image_tiles: u64, resume_tiles: u64) -> bool {
    ((resume_tiles) <= (image_tiles))
}

/// The tiles a ring image still stands for after its entry was cut to `keep` tiles.
#[inline]
pub fn hc_ring_cover_after_cut(image_tiles: u64, keep: u64) -> u64 {
    (image_tiles).min(keep)
}

/// Is a request about to drop kept positions that host memory lacks? Only when something is
/// unsaved and the request shares fewer rows with the held prompt than the last kept position
/// needs: the positions behind the shared rows are dropped.
#[inline]
pub fn hc_loses_unsaved(unsaved: bool, cap: u64, kept_rows: u64) -> bool {
    ((unsaved) && (((cap) < (kept_rows))))
}

/// Must that request first copy them out, on its own time? Only for a conversation that has
/// shown it goes on: the request that left the state took rows over itself (`reused_rows`). A
/// prompt that was only ever prefilled once (a batch of unrelated requests looks like that) is
/// saved in idle time or not at all, so no request pays for a prefix nobody comes back to.
#[inline]
pub fn hc_must_flush(unsaved: bool, reused_rows: u64, cap: u64, kept_rows: u64) -> bool {
    ((hc_loses_unsaved(unsaved, cap, kept_rows)) && (((reused_rows) > (0_u64))))
}

/// Can anything resume from an entry with this many kept positions? Not from one with none: its
/// rows have no state to continue from.
#[inline]
pub fn hc_resumable(states: u64) -> bool {
    ((states) > (0_u64))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcTier {
    HcPrefilled,
    HcFromDevice,
    HcFromHost,
}

/// What a request reports: nothing reused means everything was prefilled, whatever was copied;
/// rows reused after a restore came from host memory, any others were still on the device.
#[inline]
pub fn hc_tier(restored: bool, reused_rows: u64) -> HcTier {
    match (restored, reused_rows) {
        (true, 0_u64) => HcTier::HcPrefilled,
        (true, __rb_n0 @ 1_u64..=u64::MAX) => { let p = __rb_n0 - 1_u64; HcTier::HcFromHost },
        (false, 0_u64) => HcTier::HcPrefilled,
        (false, __rb_n0 @ 1_u64..=u64::MAX) => { let p = __rb_n0 - 1_u64; HcTier::HcFromDevice },
    }
}

/// Is candidate a (a resume point at row `a_pos`, in an entry last used at tick `a_used`) a
/// better place to resume from than candidate b? The further point, and among equal points the
/// entry used more recently.
#[inline]
pub fn hc_resume_better(a_pos: u64, a_used: u64, b_pos: u64, b_used: u64) -> bool {
    ((((a_pos) > (b_pos))) || (((((a_pos) == (b_pos))) && (((a_used) > (b_used))))))
}

/// Does the save of the held prompt go into this entry instead of the best one found so far
/// (`best_common`: the tiles the prompt shares with that one, 0 while there is none)? Only an
/// entry of this engine that can be read, that the prompt continues (`hc_continues`), and that
/// shares more whole tiles with the prompt.
#[inline]
pub fn hc_continue_pick(same_engine: bool, readable: bool, common: u64, tiles: u64, best_common: u64) -> bool {
    ((((same_engine) && (readable))) && (((hc_continues(common, tiles)) && (((common) > (best_common))))))
}

/// Does the kept position after `state_tiles` whole tiles stay when its entry is cut to `keep`?
#[inline]
pub fn hc_state_survives_cut(state_tiles: u64, keep: u64) -> bool {
    ((state_tiles) <= (keep))
}

/// May a restore read the entry up to the state after `tiles` whole tiles? Only an entry that
/// is readable, and only tiles it holds.
#[inline]
pub fn hc_may_read(e: HcEntry, tiles: u64) -> bool {
    ((hc_readable(e)) && (((tiles) <= (hc_tiles(e)))))
}

/// The restore ended. `ok`: every byte reached the device.
#[inline]
pub fn hc_read_done(e: HcEntry, ok: bool) -> HcEntry {
    match ok {
        true => hc_end_read(e),
        false => hc_abort(e),
    }
}

/// Does a restore copy the entry's ring image to the device? Only on an engine that has rings
/// (`ring_bytes`), only an image that serves the resume point (`hc_ring_serves`), and not when
/// the device's rings are that image already.
#[inline]
pub fn hc_ring_restore(ring_bytes: u64, serves: bool, on_device: bool) -> bool {
    ((((ring_bytes) > (0_u64))) && (((serves) && ((!(on_device))))))
}

/// First position whose drafter row counts as valid after a restore that resumes at
/// `resume_pos`: the first one valid in the entry's image when the engine has rings and the
/// image serves the resume point, else the resume point itself (the rings then hold rows of
/// whatever ran before).
#[inline]
pub fn hc_ring_floor(ring_bytes: u64, has_image: bool, image_from: u64, resume_pos: u64) -> u64 {
    match (ring_bytes, has_image) {
        (0_u64, true) => resume_pos,
        (0_u64, false) => resume_pos,
        (__rb_n0 @ 1_u64..=u64::MAX, true) => { let p = __rb_n0 - 1_u64; image_from },
        (__rb_n0 @ 1_u64..=u64::MAX, false) => { let p = __rb_n0 - 1_u64; resume_pos },
    }
}

/// May a save copy the rows of `upto` whole tiles? Only rows a prefill wrote
/// (`hc_rows_saveable`), and only tiles the K/V caches hold.
#[inline]
pub fn hc_save_ok(upto: u64, tile: u64, held_rows: u64, cache_tiles: u64) -> bool {
    ((hc_rows_saveable(upto, tile, held_rows)) && (((upto) <= (cache_tiles))))
}

/// Are the rows of tile `index` of a batch (0: its first) complete in host memory, with `done`
/// of the batch's pieces copied and `per_tile` pieces to a tile? Only when every piece of that
/// tile and of the tiles before it is.
#[inline]
pub fn hc_tile_copied(index: u64, per_tile: u64, done: u64) -> bool {
    ((((1_u64).checked_add(index).expect("a number past 64 bits")).checked_mul(per_tile).expect("a number past 64 bits")) <= (done))
}

/// Did a copy leave its entry more whole tiles than it had?
#[inline]
pub fn hc_rows_added(before: u64, after: u64) -> bool {
    ((before) < (after))
}

/// Does the entry hold every tile a batch of rows set out to reach?
#[inline]
pub fn hc_rows_complete(tiles_now: u64, target: u64) -> bool {
    ((target) <= (tiles_now))
}

/// Is a copy of `all` pieces whole, with `done` of them finished?
#[inline]
pub fn hc_copy_whole(done: u64, all: u64) -> bool {
    ((all) <= (done))
}

/// Does a save copy the state at a kept position? Only one the entry lacks, at a position its
/// rows reach.
#[inline]
pub fn hc_state_wanted(already: bool, state_tiles: u64, entry_tiles: u64) -> bool {
    (((!(already))) && (((state_tiles) <= (entry_tiles))))
}

/// Is the state a save just copied kept by its entry? Only a whole copy, at a position inside
/// the rows the entry holds.
#[inline]
pub fn hc_state_kept(done: u64, all: u64, state_tiles: u64, entry_tiles: u64) -> bool {
    ((hc_copy_whole(done, all)) && (((state_tiles) <= (entry_tiles))))
}

/// May the kept position after `state_tiles` tiles leave an entry that has one too many? Never
/// the one the save just reached (`last_tiles`): the next turn resumes there.
#[inline]
pub fn hc_state_may_leave(state_tiles: u64, last_tiles: u64) -> bool {
    (!(((state_tiles) == (last_tiles))))
}

/// May the server's idle work take the engine? Only a ready engine that no request is using.
#[inline]
pub fn hc_idle_may_take(active: u64, ready: bool) -> bool {
    ((ready) && (((active) == (0_u64))))
}

/// May the K/V caches of an engine be copied tile by tile, and if not, why not?
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcLayout {
    HcLayoutOk,
    HcLayoutEmpty,
    HcLayoutTile,
    HcLayoutSize,
}

#[inline]
pub fn hc_layout_pick(some: bool, tiled: bool, sized: bool) -> HcLayout {
    match some {
        false => HcLayout::HcLayoutEmpty,
        true => match tiled {
        false => HcLayout::HcLayoutTile,
        true => match sized {
        true => HcLayout::HcLayoutOk,
        false => HcLayout::HcLayoutSize,
    },
    },
    }
}

/// `caches` caches of `cache_bytes` each, `chunks` chunks of `chunk_rows` rows, `heads` heads
/// of rows of `row_bytes`; rows are written in blocks of `block` rows. A tile's rows are one
/// device range per cache and head only when the tile divides a chunk and is whole blocks, and
/// the ranges are where the copies expect them only when a cache is exactly chunks x heads x
/// rows x row bytes.
#[inline]
pub fn hc_layout(caches: u64, chunks: u64, chunk_rows: u64, heads: u64, row_bytes: u64, tile: u64, block: u64, cache_bytes: u64) -> HcLayout {
    hc_layout_pick(((((caches) > (0_u64))) && (((((tile) > (0_u64))) && (((((chunks) > (0_u64))) && (((((heads) > (0_u64))) && (((row_bytes) > (0_u64)))))))))), (((({ let __a = chunk_rows; let __b = tile; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((({ let __a = tile; let __b = block; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64)))), ((cache_bytes) == ((((chunks).checked_mul(heads).expect("a number past 64 bits")).checked_mul(chunk_rows).expect("a number past 64 bits")).checked_mul(row_bytes).expect("a number past 64 bits"))))
}

#[inline]
pub fn hc_layout_ok(l: HcLayout) -> bool {
    match l {
        HcLayout::HcLayoutOk => true,
        HcLayout::HcLayoutEmpty => false,
        HcLayout::HcLayoutTile => false,
        HcLayout::HcLayoutSize => false,
    }
}

/// Tiles a save to `upto` whole tiles adds to an entry that holds `have` of them.
#[inline]
pub fn hc_new_tiles(upto: u64, have: u64) -> u64 {
    (upto).saturating_sub(have)
}

#[inline]
pub fn hc_ring_part(ring_copy: bool, ring_charge: u64) -> u64 {
    match ring_copy {
        true => ring_charge,
        false => 0_u64,
    }
}

/// Bytes a save adds to the entry it writes into: the rows of the tiles the entry lacks, the
/// state at the kept positions it lacks (`held_states` of the `kept` positions are in the entry
/// already, and in the ledger), and a ring image when one is copied.
#[inline]
pub fn hc_save_need(upto: u64, have: u64, tile_charge: u64, kept: u64, held_states: u64, state_charge: u64, ring_copy: bool, ring_charge: u64) -> u64 {
    (((hc_new_tiles(upto, have)).checked_mul(tile_charge).expect("a number past 64 bits")).checked_add(((kept).saturating_sub(held_states)).checked_mul(state_charge).expect("a number past 64 bits")).expect("a number past 64 bits")).checked_add(hc_ring_part(ring_copy, ring_charge)).expect("a number past 64 bits")
}

/// Bytes of the spare segments of one size that an allocation of `wanted_segments` of that
/// size takes again.
#[inline]
pub fn hc_spare_credit(spare_segments: u64, wanted_segments: u64, seg_charge: u64) -> u64 {
    ((spare_segments).min(wanted_segments)).checked_mul(seg_charge).expect("a number past 64 bits")
}

/// Bytes a save may take now without evicting: the budget's free bytes, and no more than the
/// host has available plus what the save gave back and takes again.
/// The smaller of the budget's free bytes and host_available + reusable, computed as
/// min(free, reusable) + min(free - reusable, host_available) (`hc_take_split`): never above the
/// free bytes, so it cannot overflow, also when the host figure is the largest value (not read).
#[inline]
pub fn hc_take_now(budget_free: u64, host_available: u64, reusable: u64) -> u64 {
    ((budget_free).min(reusable)).checked_add(((budget_free).saturating_sub(reusable)).min(host_available)).expect("a number past 64 bits")
}

/// Do the spare segments an allocation cannot take again go back to the system first? When the
/// host cannot give what the allocation needs beyond what it takes again, and there are some.
/// host_available + reusable < need is asked as reusable < need and host_available < need -
/// reusable (`hc_lt_split`), so the largest host figure (not read) cannot overflow it.
#[inline]
pub fn hc_spares_return(need: u64, host_available: u64, reusable: u64, unusable: u64) -> bool {
    ((((unusable) > (0_u64))) && (((((reusable) < (need))) && (((host_available) < ((need).saturating_sub(reusable)))))))
}

/// What is still available after one more group of the chain: no more than before it, and no
/// more than that group has left when it has a limit.
#[inline]
pub fn hc_chain_step(so_far: u64, has_limit: bool, limit: u64, in_use: u64) -> u64 {
    hc_available(so_far, has_limit, limit, in_use)
}

/// Does the image fall short of the entry's last kept position (`last_kept_tiles`: the whole
/// tiles of it, 0 for an entry with none)? An entry without an image is always short.
#[inline]
pub fn hc_ring_short(has_image: bool, image_tiles: u64, last_kept_tiles: u64) -> bool {
    (((!(has_image))) || (((image_tiles) < (last_kept_tiles))))
}

/// Does a save copy the drafter's rings now? On an engine that has rings, when everything before
/// them was copied whole (a save that was cut short gives the card up at once), and the entry's
/// image is short of what the entry keeps.
#[inline]
pub fn hc_ring_due(ring_bytes: u64, complete: bool, has_image: bool, image_tiles: u64, last_kept_tiles: u64) -> bool {
    ((((ring_bytes) > (0_u64))) && (((complete) && (hc_ring_short(has_image, image_tiles, last_kept_tiles)))))
}

/// Is everything the device holds for its prompt in host memory after a save? Only when no copy
/// of it was cut short, and (on an engine with rings) the entry's image covers its last kept
/// position.
#[inline]
pub fn hc_saved_whole(complete: bool, ring_bytes: u64, has_image: bool, image_tiles: u64, last_kept_tiles: u64) -> bool {
    ((complete) && ((!(((((ring_bytes) > (0_u64))) && (hc_ring_short(has_image, image_tiles, last_kept_tiles)))))))
}

/// Does a kept position stay in an entry that keeps at most `cap` of them, with `above` positions
/// (of the entry and of the save together) lying further into the prompt? The positions nearest
/// the start leave first (`hc_state_leaves_first`), so one stays while fewer than `cap` lie above
/// it.
#[inline]
pub fn hc_state_stays(above: u64, cap: u64) -> bool {
    ((above) < (cap))
}

/// Does a save copy, and is it charged for, the state at a kept position? One the entry lacks at
/// a position its rows reach (`hc_state_wanted`), and that the entry will keep: a state that would
/// leave again at the end of the same save is not copied.
#[inline]
pub fn hc_state_due(already: bool, state_tiles: u64, entry_tiles: u64, above: u64, cap: u64) -> bool {
    ((hc_state_wanted(already, state_tiles, entry_tiles)) && (hc_state_stays(above, cap)))
}

/// Bytes of one piece.
#[inline]
pub fn hc_piece_len(tile: u64, row_bytes: u64) -> u64 {
    (tile).checked_mul(row_bytes).expect("a number past 64 bits")
}

/// Bytes of one head's rows in one chunk.
#[inline]
pub fn hc_head_bytes(tiles_per_chunk: u64, tile: u64, row_bytes: u64) -> u64 {
    (tiles_per_chunk).checked_mul(hc_piece_len(tile, row_bytes)).expect("a number past 64 bits")
}

/// Bytes of one chunk.
#[inline]
pub fn hc_chunk_bytes(heads: u64, tiles_per_chunk: u64, tile: u64, row_bytes: u64) -> u64 {
    (heads).checked_mul(hc_head_bytes(tiles_per_chunk, tile, row_bytes)).expect("a number past 64 bits")
}

/// Bytes of one cache.
#[inline]
pub fn hc_cache_span(chunks: u64, heads: u64, tiles_per_chunk: u64, tile: u64, row_bytes: u64) -> u64 {
    (chunks).checked_mul(hc_chunk_bytes(heads, tiles_per_chunk, tile, row_bytes)).expect("a number past 64 bits")
}

/// Tiles of one chunk, and whether they fill it exactly (a tile then never straddles two chunks).
#[inline]
pub fn hc_tiles_per_chunk(chunk_rows: u64, tile: u64) -> u64 {
    { let __a = chunk_rows; let __b = tile; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

#[inline]
pub fn hc_tiles_fill_chunk(tiles_per_chunk: u64, tile: u64, chunk_rows: u64) -> bool {
    (((tiles_per_chunk).checked_mul(tile).expect("a number past 64 bits")) == (chunk_rows))
}

/// Tiles the caches hold.
#[inline]
pub fn hc_cache_tiles(chunks: u64, tiles_per_chunk: u64) -> u64 {
    (chunks).checked_mul(tiles_per_chunk).expect("a number past 64 bits")
}

/// The chunk a tile lies in, its place among the tiles of that chunk, and the tile that lies at
/// a place.
#[inline]
pub fn hc_tile_chunk(t: u64, tiles_per_chunk: u64) -> u64 {
    { let __a = t; let __b = tiles_per_chunk; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

#[inline]
pub fn hc_tile_slot(t: u64, tiles_per_chunk: u64) -> u64 {
    { let __a = t; let __b = tiles_per_chunk; if __b == 0_u64 { __a } else { __a % __b } }
}

#[inline]
pub fn hc_tile_at(chunk: u64, slot: u64, tiles_per_chunk: u64) -> u64 {
    (slot).checked_add((chunk).checked_mul(tiles_per_chunk).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// Is this the piece of tile `t` for this cache and head, at a place the caches have? The caller
/// asks before it uses the offsets below: the place must be the tile's (`hc_tile_at`), and the
/// chunk, the place in it, the head and the cache must each be one the layout has.
#[inline]
pub fn hc_piece_inside(t: u64, chunk: u64, chunks: u64, slot: u64, tiles_per_chunk: u64, head: u64, heads: u64, cache: u64, caches: u64) -> bool {
    ((((((((((hc_tile_at(chunk, slot, tiles_per_chunk)) == (t))) && (((chunk) < (chunks))))) && (((slot) < (tiles_per_chunk))))) && (((head) < (heads))))) && (((cache) < (caches))))
}

/// Where a piece starts in its cache.
#[inline]
pub fn hc_piece_dev_off(chunk: u64, slot: u64, head: u64, heads: u64, tiles_per_chunk: u64, tile: u64, row_bytes: u64) -> u64 {
    (((slot).checked_mul(hc_piece_len(tile, row_bytes)).expect("a number past 64 bits")).checked_add((head).checked_mul(hc_head_bytes(tiles_per_chunk, tile, row_bytes)).expect("a number past 64 bits")).expect("a number past 64 bits")).checked_add((chunk).checked_mul(hc_chunk_bytes(heads, tiles_per_chunk, tile, row_bytes)).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// Bytes of a tile's segment, and where a piece starts in it.
#[inline]
pub fn hc_tile_bytes(caches: u64, heads: u64, tile: u64, row_bytes: u64) -> u64 {
    (caches).checked_mul((heads).checked_mul(hc_piece_len(tile, row_bytes)).expect("a number past 64 bits")).expect("a number past 64 bits")
}

#[inline]
pub fn hc_piece_host_off(cache: u64, head: u64, heads: u64, tile: u64, row_bytes: u64) -> u64 {
    ((head).checked_mul(hc_piece_len(tile, row_bytes)).expect("a number past 64 bits")).checked_add((cache).checked_mul((heads).checked_mul(hc_piece_len(tile, row_bytes)).expect("a number past 64 bits")).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// Device pieces of one tile.
#[inline]
pub fn hc_pieces_per_tile(caches: u64, heads: u64) -> u64 {
    (caches).checked_mul(heads).expect("a number past 64 bits")
}

/// Bytes the first copies through the ring are measured with: no more than a cache holds.
#[inline]
pub fn hc_calibrate_bytes(wanted: u64, cache_bytes: u64) -> u64 {
    (wanted).min(cache_bytes)
}

/// Bytes a restore copies to the device, as the copy is weighed against the prefill it replaces
/// (`hc_copy_wins`): the tiles the device no longer holds, the state at the resume point, and the
/// rings when they are copied.
#[inline]
pub fn hc_restore_bytes(tiles: u64, tile_bytes: u64, state_bytes: u64, ring_copy: bool, ring_bytes: u64) -> u64 {
    (((tiles).checked_mul(tile_bytes).expect("a number past 64 bits")).checked_add(state_bytes).expect("a number past 64 bits")).checked_add(hc_ring_part(ring_copy, ring_bytes)).expect("a number past 64 bits")
}

/// Device ranges of other sizes (a kept position's state, the drafter's rings) follow each other
/// in a segment: where the next one starts, and whether one lies inside the segment.
#[inline]
pub fn hc_range_end(off: u64, bytes: u64) -> u64 {
    (off).checked_add(bytes).expect("a number past 64 bits")
}

#[inline]
pub fn hc_range_inside(off: u64, bytes: u64, seg_bytes: u64) -> bool {
    (((off).checked_add(bytes).expect("a number past 64 bits")) <= (seg_bytes))
}

/// Bytes placed next: what is left of the piece, and no more than the buffer has room for.
#[inline]
pub fn xf_take(len: u64, off: u64, cap: u64, fill: u64) -> u64 {
    ((len).saturating_sub(off)).min((cap).saturating_sub(fill))
}

/// Is the buffer handed to the link before more is placed? When it has no room left.
#[inline]
pub fn xf_buf_full(fill: u64, cap: u64) -> bool {
    ((cap) <= (fill))
}

#[inline]
pub fn xf_next_if(inside: bool, next: u64) -> u64 {
    match inside {
        true => next,
        false => 0_u64,
    }
}

/// The buffer after buffer `cur` of `bufs`, around the ring.
#[inline]
pub fn xf_next_buf(cur: u64, bufs: u64) -> u64 {
    xf_next_if((((1_u64).checked_add(cur).expect("a number past 64 bits")) < (bufs)), (1_u64).checked_add(cur).expect("a number past 64 bits"))
}

/// Do the bytes placed now go into the command before them? Only when they follow it both on
/// the device and in the ring buffer.
#[inline]
pub fn xf_cmd_joins(prev_dev: u64, prev_len: u64, dev_addr: u64, prev_ring: u64, fill: u64) -> bool {
    (((((prev_dev).checked_add(prev_len).expect("a number past 64 bits")) == (dev_addr))) && ((((prev_ring).checked_add(prev_len).expect("a number past 64 bits")) == (fill))))
}

/// The host copy of one buffer is cut into a share for each copy thread. Bytes of a job given to
/// the thread now: what is left of the job, and for every thread but the last no more than its
/// share has room for. Any share is correct; it only spreads the work.
#[inline]
pub fn xf_part_take(len: u64, off: u64, share: u64, used: u64, last: bool) -> u64 {
    match last {
        true => (len).saturating_sub(off),
        false => xf_take(len, off, share, used),
    }
}

/// Does the work go on with the next thread? When this one has its share, and is not the last.
#[inline]
pub fn xf_part_full(used: u64, share: u64, last: bool) -> bool {
    ((((share) <= (used))) && ((!(last))))
}

/// The probe moves slices of one size: where slice `index` starts, and whether it lies inside
/// `total` bytes.
#[inline]
pub fn xf_slice_off(index: u64, size: u64) -> u64 {
    (index).checked_mul(size).expect("a number past 64 bits")
}

#[inline]
pub fn xf_slice_fits(index: u64, size: u64, total: u64) -> bool {
    (((size).checked_add(xf_slice_off(index, size)).expect("a number past 64 bits")) <= (total))
}

/// Where the probe's command `k` of buffer `b` reads or writes the device (`per_buf` commands to
/// a buffer), and whether the whole round lies inside the device bytes it was given.
#[inline]
pub fn xf_probe_dev_off(b: u64, per_buf: u64, k: u64, cmd: u64) -> u64 {
    xf_slice_off((k).checked_add((b).checked_mul(per_buf).expect("a number past 64 bits")).expect("a number past 64 bits"), cmd)
}

#[inline]
pub fn xf_probe_span(bufs: u64, per_buf: u64, cmd: u64) -> u64 {
    ((bufs).checked_mul(per_buf).expect("a number past 64 bits")).checked_mul(cmd).expect("a number past 64 bits")
}

#[inline]
pub fn xf_probe_span_fits(bufs: u64, per_buf: u64, cmd: u64, dev_bytes: u64) -> bool {
    ((xf_probe_span(bufs, per_buf, cmd)) <= (dev_bytes))
}

/// A chat request leaves idle work pending (the save of what the card holds). Any connection
/// that ends looks whether it can start it. Is it started now? Only when some is pending and the
/// engine may be taken (`hc_idle_may_take`).
#[inline]
pub fn hc_idle_starts(due: bool, active: u64, ready: bool) -> bool {
    ((due) && (hc_idle_may_take(active, ready)))
}

/// Is idle work still pending after a caller looked? Unless that caller started it.
#[inline]
pub fn hc_idle_left(due: bool, started: bool) -> bool {
    ((due) && ((!(started))))
}

/// Ordinary host memory the copy probe holds at its peak: one buffer as large as the device
/// bytes it moves, or the two buffers of its host-copy test.
#[inline]
pub fn xf_probe_host_need(device_bytes: u64, copy_bytes: u64) -> u64 {
    (device_bytes).max((copy_bytes).checked_add(copy_bytes).expect("a number past 64 bits"))
}

/// May `need` bytes of host memory be taken now, with `available` bytes available now?
#[inline]
pub fn hm_admit(need: u64, available: u64) -> bool {
    ((need) <= (available))
}

/// Fresh host memory an allocation of `need` bytes takes: what it needs beyond the mapped
/// segments it takes again (`reused` bytes of them, memory the process already has).
#[inline]
pub fn hm_fresh(need: u64, reused: u64) -> u64 {
    (need).saturating_sub(reused)
}

/// Does a leave with `left` bytes cover one more mapping of `bytes`?
#[inline]
pub fn hm_covers(left: u64, bytes: u64) -> bool {
    ((bytes) <= (left))
}

/// What a leave has left once a mapping of `bytes` was taken out of it.
#[inline]
pub fn hm_left(left: u64, bytes: u64) -> u64 {
    (left).saturating_sub(bytes)
}

/// The budget of a server that names none is taken from what is available (`hc_default_budget`).
/// May it be, when the limits of the process are established (`limits_known`: what the host has
/// available was read, and so was the limit of every memory-controlled group the process is
/// in)? Not otherwise: a share of a figure that leaves out a limit can be more than that limit
/// allows, and the kernel stops a process that takes it. The operator who names a budget knows
/// the limit; the server does not guess one.
#[inline]
pub fn hc_default_allowed(limits_known: bool) -> bool {
    limits_known
}

/// Host memory the store may count on at a reading: the bytes read as available, or the bytes
/// its entries would give back to the host. All of them when the limits of the process are
/// established, or when the operator named the budget (it bounds the store then, and what
/// could be read still does). None otherwise: a limit can stop being readable while the server
/// runs, and a figure that leaves a limit out is no ground to take memory on. The store then
/// goes on with the memory it has (a save takes the segments of the entries that leave for it).
#[inline]
pub fn hc_host_counted(limits_known: bool, budget_named: bool, bytes: u64) -> u64 {
    match limits_known {
        true => bytes,
        false => match budget_named {
        true => bytes,
        false => 0_u64,
    },
    }
}
