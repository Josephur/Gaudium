//! Reusing the rows of an earlier prompt: how far two prompts agree, which slot is taken and which is dropped.
//!
//! Prefix reuse across requests: a request whose prompt starts with tokens the engine still holds
//! state for prefills only the rest.
//!
//! What the engine holds after a request: the positional K/V rows its prefill wrote, and, in a
//! small number of device slots, the recurrent state of the model after some whole prefill tiles
//! of that prompt (a "kept position"). A later request resumes from a kept position inside the
//! prefix it shares with the held prompt.

/// Two image runs at the same place of two prompts hold the same picture: they start at the same
/// slot, have the same token grid, and the pixels the vision tower reads are the same.
#[inline]
pub fn pc_image_same(same_start: bool, same_grid: bool, same_pixels: bool) -> bool {
    ((same_start) && (((same_grid) && (same_pixels))))
}

/// Slot limit of reuse after looking at one pair of image runs (the k-th of the held prompt and
/// the k-th of the new one), given `later`, the limit the pairs after it leave: a pair that
/// differs stops reuse before the earlier of its two runs.
#[inline]
pub fn pc_image_limit(same: bool, start_held: u64, start_new: u64, later: u64) -> u64 {
    match same {
        true => later,
        false => ((start_held).min(start_new)).min(later),
    }
}

/// Rows of the new prompt that count as the same as the held one: the common token prefix, cut
/// at the image limit (the image-pad tokens of two different pictures are the same token ids).
#[inline]
pub fn pc_cap(lcp_tokens: u64, image_limit: u64) -> u64 {
    (lcp_tokens).min(image_limit)
}

/// May this request resume from held state at all? Not when it asked for a cold prefill, not
/// when the K/V rows were zeroed since they were written (a reset after a failed request, or a
/// reset mode that zeroes them every time), not on an engine that cannot.
#[inline]
pub fn pc_request_may_reuse(wanted: bool, rows_zeroed: bool, supported: bool) -> bool {
    ((wanted) && ((((!(rows_zeroed))) && (supported))))
}

/// One device slot for the recurrent state of the model after `tiles` whole prefill tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcSlot {
    PcEmpty,
    PcWriting(u64),
    PcHeld(u64),
}

/// The running request starts to write the state after `tiles` tiles into the slot.
#[inline]
pub fn pc_begin_write(s: PcSlot, tiles: u64) -> PcSlot {
    PcSlot::PcWriting(tiles)
}

/// The request ended before the tile that writes the slot finished.
#[inline]
pub fn pc_abort(s: PcSlot) -> PcSlot {
    match s {
        PcSlot::PcEmpty => PcSlot::PcEmpty,
        PcSlot::PcWriting(t) => PcSlot::PcEmpty,
        PcSlot::PcHeld(t) => PcSlot::PcHeld(t),
    }
}

/// A request may resume from the slot.
#[inline]
pub fn pc_readable(s: PcSlot) -> bool {
    match s {
        PcSlot::PcEmpty => false,
        PcSlot::PcWriting(t) => false,
        PcSlot::PcHeld(t) => true,
    }
}

/// The slot holds nothing a new position would replace.
#[inline]
pub fn pc_is_free(s: PcSlot) -> bool {
    match s {
        PcSlot::PcEmpty => true,
        PcSlot::PcWriting(t) => false,
        PcSlot::PcHeld(t) => false,
    }
}

/// Whole tiles the slot's state stands after (0 for a slot that holds none).
#[inline]
pub fn pc_slot_tiles(s: PcSlot) -> u64 {
    match s {
        PcSlot::PcEmpty => 0_u64,
        PcSlot::PcWriting(t) => t,
        PcSlot::PcHeld(t) => t,
    }
}

/// Row position after `tiles` whole tiles of `tile` rows.
#[inline]
pub fn pc_boundary(tiles: u64, tile: u64) -> u64 {
    (tiles).checked_mul(tile).expect("a number past 64 bits")
}

#[inline]
pub(crate) fn pc_retain_if(t: u64, ok: bool) -> PcSlot {
    match ok {
        true => PcSlot::PcHeld(t),
        false => PcSlot::PcEmpty,
    }
}

/// What a slot is worth for a new prompt that shares `cap` rows with the held one: a held
/// position inside those rows stays, everything else is dropped (the rows behind it are about to
/// be overwritten). A slot left in `PcWriting` by a request that never finished it is dropped.
#[inline]
pub fn pc_retain(s: PcSlot, cap: u64, tile: u64) -> PcSlot {
    match s {
        PcSlot::PcEmpty => PcSlot::PcEmpty,
        PcSlot::PcWriting(t) => PcSlot::PcEmpty,
        PcSlot::PcHeld(t) => pc_retain_if(t, ((pc_boundary(t, tile)) <= (cap))),
    }
}

/// May a request that resumes after `resume_tiles` tiles of a prompt of `prompt_len` rows keep
/// the state after `tiles` tiles? Only a state the request computes itself (past its resume
/// point) at the end of a whole tile that is not the end of the prompt: the state at the end of
/// the prompt is the one decode continues from, and it is not a prefill tile's state when the
/// prompt ends inside a tile.
#[inline]
pub fn pc_capture_ok(tiles: u64, resume_tiles: u64, prompt_len: u64, tile: u64) -> bool {
    ((((resume_tiles) < (tiles))) && (((pc_boundary(tiles, tile)) < (prompt_len))))
}

/// Rows at the end of a prompt that the next turn's prompt may render differently (the opening
/// of the answer): the position a request keeps first lies before them. Measured with the chat
/// template of the served model: the next turn shares the whole prompt, or all but its last row
/// when the client does not send the reasoning back.
#[inline]
pub fn pc_tail_guard() -> u64 {
    8_u64
}

/// Tiles of the first position a request wants to keep: the last tile boundary an appended
/// turn can still share.
#[inline]
pub fn pc_anchor_tiles(prompt_len: u64, tile: u64) -> u64 {
    { let __a = (prompt_len).saturating_sub((pc_tail_guard()).checked_add(1_u64).expect("a number past 64 bits")); let __b = tile; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// Tiles the `rank`-th wanted position lies before the anchor: 0, 1, 3, 7, ... A request that
/// prefills a long prompt keeps a thinning trail behind it, so that a later prompt that leaves
/// the held one anywhere finds a kept position at most about as far back again.
#[inline]
pub fn pc_ladder_back(rank: u64) -> u64 {
    match rank {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; (1_u64).checked_add((2_u64).checked_mul(pc_ladder_back(p)).expect("a number past 64 bits")).expect("a number past 64 bits") },
    }
}

/// Tiles of the `rank`-th wanted position.
#[inline]
pub fn pc_ladder_tiles(anchor: u64, rank: u64) -> u64 {
    (anchor).saturating_sub(pc_ladder_back(rank))
}

/// How little a kept position is worth: its rank on the ladder of the request that wrote it,
/// plus the requests since it was written or last resumed from.
#[inline]
pub fn pc_cost(rank: u64, seq_now: u64, seq_used: u64) -> u64 {
    (rank).checked_add((seq_now).saturating_sub(seq_used)).expect("a number past 64 bits")
}

/// Victim class of a slot for a new position: 0 = free, 1 = holds a position, 2 = holds the
/// position the running request resumes from, 3 = not available (being written, or the resume
/// slot when the tile that would write it is the tile that reads it).
#[inline]
pub(crate) fn pc_victim_class_held(is_resume: bool, same_tile: bool) -> u64 {
    match is_resume {
        false => 1_u64,
        true => match same_tile {
        true => 3_u64,
        false => 2_u64,
    },
    }
}

#[inline]
pub fn pc_victim_class(s: PcSlot, is_resume: bool, same_tile: bool) -> u64 {
    match s {
        PcSlot::PcEmpty => 0_u64,
        PcSlot::PcWriting(t) => 3_u64,
        PcSlot::PcHeld(t) => pc_victim_class_held(is_resume, same_tile),
    }
}

/// May a slot of this class be written at all?
#[inline]
pub fn pc_class_usable(class: u64) -> bool {
    ((class) < (3_u64))
}

/// Is slot a a better place for a new position than slot b? A lower class first, and among
/// slots of one class the one whose position is worth less.
#[inline]
pub fn pc_victim_better(a_class: u64, a_cost: u64, b_class: u64, b_cost: u64) -> bool {
    ((((a_class) < (b_class))) || (((((a_class) == (b_class))) && (((a_cost) > (b_cost))))))
}

/// May a new position worth `new_cost` take a slot of this class and cost? A free slot always;
/// a held position only when the new one is worth more.
#[inline]
pub fn pc_may_take(new_cost: u64, class: u64, cost: u64) -> bool {
    match class {
        0_u64 => true,
        __rb_n0 @ 1_u64..=u64::MAX => { let c = __rb_n0 - 1_u64; ((pc_class_usable((1_u64).checked_add(c).expect("a number past 64 bits"))) && (((new_cost) < (cost)))) },
    }
}

/// Do `slots` slots of `slot_bytes` fit beside `base` planned bytes in `usable` bytes?
#[inline]
pub(crate) fn pc_plan_fits(slots: u64, slot_bytes: u64, base: u64, usable: u64) -> bool {
    (((base).checked_add((slots).checked_mul(slot_bytes).expect("a number past 64 bits")).expect("a number past 64 bits")) <= (usable))
}

#[inline]
pub(crate) fn pc_grant_pick(slots: u64, ok: bool) -> u64 {
    match ok {
        true => slots,
        false => 0_u64,
    }
}

/// The slots a load allocates, given the count the budget rule granted: that count when it fits
/// beside the rest of the plan, none otherwise. The context is planned first; slots only ever
/// take what is left.
#[inline]
pub fn pc_grant_checked(slots: u64, slot_bytes: u64, base: u64, usable: u64) -> u64 {
    // TODO(proof #1217): all of the slots or none, and those granted fit beside the plan in what is usable.
    #[cfg(feature = "rattle")]
    return crate::with_rattle::pc_grant_checked(slots, slot_bytes, base, usable);
    #[cfg(not(feature = "rattle"))]
    pc_grant_checked_in_rust(slots, slot_bytes, base, usable)
}

/// `pc_grant_checked` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn pc_grant_checked_in_rust(slots: u64, slot_bytes: u64, base: u64, usable: u64) -> u64 {
    pc_grant_pick(slots, pc_plan_fits(slots, slot_bytes, base, usable))
}

/// First position a resumed request's drafter may read: rows from `prev_from` on were valid
/// before the request, rows from `resume` on are written again by its prefill.
#[inline]
pub fn pc_ring_flo(prev_from: u64, resume: u64) -> u64 {
    (prev_from).min(resume)
}

/// First valid position after a request that resumed at `resume` and wrote rows up to
/// `written_end` (exclusive) into a ring of `ring_rows` rows: writing position p overwrites
/// position p - ring_rows.
#[inline]
pub(crate) fn pc_ring_from(prev_from: u64, resume: u64, written_end: u64, ring_rows: u64) -> u64 {
    (pc_ring_flo(prev_from, resume)).max((written_end).saturating_sub(ring_rows))
}

#[inline]
pub fn pc_reused_rows(prompt_len: u64, resume: u64) -> u64 {
    (resume).min(prompt_len)
}

#[inline]
pub fn pc_prefill_rows(prompt_len: u64, resume: u64) -> u64 {
    (prompt_len).saturating_sub(resume)
}

#[inline]
pub(crate) fn pc_commit_done_if(t: u64, finished: bool) -> PcSlot {
    match finished {
        true => PcSlot::PcHeld(t),
        false => PcSlot::PcWriting(t),
    }
}

/// `done_tiles` whole tiles of the prompt have finished on the device (synchronised): a slot
/// being written with the state after at most that many tiles holds it from now on; a slot
/// whose tile has not finished stays as it is; empty and held slots are not touched.
#[inline]
pub fn pc_commit_done(s: PcSlot, done_tiles: u64) -> PcSlot {
    match s {
        PcSlot::PcEmpty => PcSlot::PcEmpty,
        PcSlot::PcWriting(t) => pc_commit_done_if(t, ((t) <= (done_tiles))),
        PcSlot::PcHeld(t) => PcSlot::PcHeld(t),
    }
}

/// Is the table to be forgotten before a request is planned? When the K/V rows were zeroed since
/// its positions were written, and on an engine that cannot resume a prefill.
#[inline]
pub fn pc_table_void(rows_zeroed: bool, supported: bool) -> bool {
    ((rows_zeroed) || ((!(supported))))
}

/// Does the kept position at row `pos` take the place of the best one found so far (`best_pos`,
/// 0 while there is none)? Only a slot that is readable, at a position the reuse rule allows
/// (`valid`), and further into the prompt.
#[inline]
pub fn pc_resume_pick(readable: bool, valid: bool, pos: u64, best_pos: u64) -> bool {
    ((((readable) && (valid))) && (((pos) > (best_pos))))
}

/// Does the tile that starts after `tile_idx` whole tiles read its state from the resume slot?
/// Only the tile at the resume point of a request that resumes at all (`resume_rows` > 0).
#[inline]
pub fn pc_reads_resume_slot(tile_idx: u64, resume_tiles: u64, resume_rows: u64) -> bool {
    ((((tile_idx) == (resume_tiles))) && (((resume_rows) > (0_u64))))
}

/// First valid position of the drafter's context rows after a request, on an engine whose
/// drafter keeps `ring_rows` of them: the rule of section 7 when there is a ring, and nothing to
/// track when there is none.
#[inline]
pub fn pc_ring_after(prev_from: u64, resume: u64, written_end: u64, ring_rows: u64) -> u64 {
    match ring_rows {
        0_u64 => prev_from,
        __rb_n0 @ 1_u64..=u64::MAX => { let r = __rb_n0 - 1_u64; pc_ring_from(prev_from, resume, written_end, (1_u64).checked_add(r).expect("a number past 64 bits")) },
    }
}

/// Identify a read outside the two warm widths when a resident suffix is enabled.
/// The caller excludes writes, hits and programs needed to resume a read.
#[inline]
pub const fn pc_transient_read(rows: u64, full: u64, resident: u64) -> bool {
    resident != 0 && rows != full && rows != resident
}

/// Only short, unmasked prompt reads can share the space for the last such width.
#[inline]
pub const fn pc_short_read(rows: u64, full: u64, resident: u64, limit: u64) -> bool {
    rows != 0 && rows <= limit && pc_transient_read(rows, full, resident)
}

#[test]
fn a_one_use_read_cannot_replace_a_resident_width() {
    for rows in 1..=1024 {
        assert_eq!(pc_short_read(rows, 1024, 128, 16), rows <= 16);
        assert!(!pc_short_read(rows, 1024, 0, 16));
        assert!(!pc_transient_read(rows, 1024, 0));
        assert_eq!(pc_transient_read(rows, 1024, 128), !matches!(rows, 128 | 1024));
        assert_eq!(pc_transient_read(rows, 1024, 1024), rows != 1024);
    }
    assert!(!pc_short_read(0, 1024, 128, 16));
    assert!(!pc_short_read(16, 1024, 16, 16));
    assert!(!pc_short_read(16, 16, 128, 16));
}

/// Physical prompt-tile width for `real_rows` live rows within `capacity` available physical rows:
/// chooses the caller-supplied `resident` width when `real_rows > 0`, `resident > 0`, and
/// `real_rows <= resident <= capacity`; otherwise falls back to `canonical`.
///
/// Assumptions: `real_rows <= canonical <= capacity` holds for the caller's canonical width, and
/// the caller chooses `resident` (or `0` when no resident width is desired).
#[inline]
pub const fn pc_physical_width(
    real_rows: u64,
    capacity: u64,
    canonical: u64,
    resident: u64,
) -> u64 {
    if real_rows > 0 && resident > 0 && resident >= real_rows && resident <= capacity {
        resident
    } else {
        canonical
    }
}

#[test]
fn physical_width_selects_resident_only_when_live_and_in_capacity() {
    assert_eq!(pc_physical_width(45, 1024, 64, 1024), 1024);
    assert_eq!(pc_physical_width(1, 1024, 1, 1024), 1024);
    assert_eq!(pc_physical_width(1024, 1024, 1024, 1024), 1024);
    assert_eq!(pc_physical_width(45, 1024, 64, 0), 64);
    assert_eq!(pc_physical_width(0, 1024, 0, 1024), 0);
    assert_eq!(pc_physical_width(0, 1024, 64, 1024), 64);
    assert_eq!(pc_physical_width(46, 1024, 64, 45), 64);
    assert_eq!(pc_physical_width(45, 512, 64, 1024), 64);
    assert_eq!(pc_physical_width(u64::MAX, u64::MAX, u64::MAX, u64::MAX), u64::MAX);
    let edges = [0, 1, 16, 45, 64, 1023, 1024, u64::MAX];
    for real in edges {
        for cap in edges {
            for canon in edges {
                for res in edges {
                    let got = pc_physical_width(real, cap, canon, res);
                    if real <= canon && canon <= cap {
                        assert!(real <= got && got <= cap);
                    }
                    if real == 0 || res == 0 || res < real || res > cap {
                        assert_eq!(got, canon);
                    } else {
                        assert_eq!(got, res);
                    }
                }
            }
        }
    }
}
