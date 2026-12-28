//! Prefix parking, as `rt/src/safety/prefix_park.rt` decides it.
use super::Num;

/// The parking plan of a load, as the library answers: `code` 0 is a plan, 1 an engine with no rows to park, 2 a
/// slot that holds no whole tile, 3 a slot whose size does not fit 64 bits, 4 no slot that fits.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub code: u8,
    pub cap_tiles: u64,
    pub slot_bytes: u64,
    pub wanted: u64,
    pub slots: u64,
    pub bytes: u64,
}

extern "C" {
    fn gr_safety_park_admit_gib(bits: u64) -> Num;
    fn gr_safety_park_admit_rows(rows: u64) -> bool;
    #[allow(clippy::too_many_arguments)]
    fn gr_safety_park_plan(most: u64, rows: u64, tile: u64, runs: u64, piece: u64, state: u64, ring: u64, planned: u64, usable: u64, opened: bool, plan: *mut Plan);
    #[allow(clippy::too_many_arguments)]
    fn gr_safety_park_piece_at(slot: u64, run: u64, t: u64, slots: u64, runs: u64, cap_tiles: u64, piece: u64, slot_bytes: u64) -> Num;
    fn gr_safety_park_slot_better(first: u64, free: bool, used: u64, best_first: u64, best_free: bool, best_used: u64) -> bool;
    fn gr_safety_park_victim(first: *const u64, n_first: usize, free: *const u8, n_free: usize, used: *const u64, n_used: usize, keep: usize) -> usize;
    fn gr_safety_park_life_step(life: u8, ev: u8) -> u8;
    fn gr_safety_park_life_table(out: *mut u8, room: usize);
}

// SAFETY, where nothing else is said: the library takes plain numbers, keeps nothing and never panics.

/// The bytes of a size in GiB, for more than 0 and at most 64 GiB.
#[inline]
pub fn admit_gib(gb: f64) -> Option<u64> {
    unsafe { gr_safety_park_admit_gib(gb.to_bits()) }.get()
}

/// Whether a slot may hold so many rows.
#[inline]
pub fn admit_rows(rows: u64) -> bool {
    unsafe { gr_safety_park_admit_rows(rows) }
}

/// The plan: slots of `rows` rows in at most `most` bytes, beside `planned` bytes in `usable` if there is one.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn plan(most: u64, rows: u64, tile: u64, runs: u64, piece: u64, state: u64, ring: u64, planned: u64, usable: Option<u64>) -> Plan {
    let mut plan = Plan::default();
    // SAFETY: the library writes all of `plan` during the call.
    unsafe { gr_safety_park_plan(most, rows, tile, runs, piece, state, ring, planned, usable.unwrap_or(0), usable.is_some(), &mut plan) };
    plan
}

/// Where a piece begins in the arena, or none for one that the plan does not have.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn piece_at(slot: u64, run: u64, t: u64, slots: u64, runs: u64, cap_tiles: u64, piece: u64, slot_bytes: u64) -> Option<u64> {
    unsafe { gr_safety_park_piece_at(slot, run, t, slots, runs, cap_tiles, piece, slot_bytes) }.get()
}

/// As `pk_slot_better`.
#[inline]
pub fn slot_better(first: u64, free: bool, used: u64, best_first: u64, best_free: bool, best_used: u64) -> bool {
    unsafe { gr_safety_park_slot_better(first, free, used, best_first, best_free, best_used) }
}

/// The slot to save into, of as many as all three lists have: none is `keep`.
#[inline]
pub fn victim(first: &[u64], free: &[u8], used: &[u64], keep: Option<usize>) -> Option<usize> {
    // SAFETY: the library reads the three lists during the call.
    let at = unsafe { gr_safety_park_victim(first.as_ptr(), first.len(), free.as_ptr(), free.len(), used.as_ptr(), used.len(), keep.unwrap_or(usize::MAX)) };
    (at != usize::MAX).then_some(at)
}

/// As `pk_step`, with lives and events numbered in their order. 255 for a life or an event that is none.
#[inline]
pub fn life_step(life: u8, ev: u8) -> u8 {
    unsafe { gr_safety_park_life_step(life, ev) }
}

/// Every life after every event: entry `7 * life + ev`.
#[inline]
pub fn life_table() -> [u8; 28] {
    let mut table = [0; 28];
    // SAFETY: the library writes at most the 28 bytes of the table.
    unsafe { gr_safety_park_life_table(table.as_mut_ptr(), table.len()) };
    table
}
