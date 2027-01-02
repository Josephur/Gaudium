//! The memory decisions of `gaudium_base::decisions`, as `rt/src/safety/snapshot_mem.rt` makes them.
use super::Num;

#[repr(C)]
struct Fit {
    fits: bool,
    amount: u64,
}

#[repr(C)]
#[derive(Default)]
struct Rows {
    ok: bool,
    off: u64,
    len: u64,
}

#[repr(C)]
#[derive(Default)]
struct ChunkSlot {
    ok: bool,
    slot: u64,
    pending: u64,
}

/// The bytes of each kind, in the order of `HbmLedger`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    pub weights: u64,
    pub kv: u64,
    pub checkpoints: u64,
    pub scratch: u64,
    pub other: u64,
}

/// Why a ledger was not charged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotCharged {
    /// The bytes of this kind would not fit 64 bits.
    Past64Bits,
    /// The number names none of the five kinds.
    NoKind,
}

extern "C" {
    fn gr_safety_usable(total: u64, driver_base: u64, spare: u64) -> Num;
    fn gr_safety_fit(planned: u64, usable: u64) -> Fit;
    fn gr_safety_fit_ok(fits: bool, amount: u64) -> bool;
    fn gr_safety_fit_lhs(fits: bool, amount: u64, planned: u64, usable: u64) -> Num;
    fn gr_safety_fit_rhs(fits: bool, amount: u64, planned: u64, usable: u64) -> u64;
    fn gr_safety_plan_bytes(n: u64, lane_bytes: u64, shared: u64) -> Num;
    fn gr_safety_plan_fits(n: u64, lane_bytes: u64, shared: u64, usable: u64) -> u8;
    fn gr_safety_lanes_fit(lane_bytes: u64, shared: u64, usable: u64) -> u64;
    fn gr_safety_host_budget_fits(budget: u64, pinned: u64, available: u64) -> bool;
    fn gr_safety_ledger_empty(out: &mut Ledger);
    fn gr_safety_ledger_add(l: &Ledger, kind: u8, bytes: u64, out: &mut Ledger) -> u8;
    fn gr_safety_ledger_matches(l: &Ledger, said: &Ledger) -> bool;
    fn gr_safety_ledger_total(weights: u64, kv: u64, checkpoints: u64, scratch: u64, other: u64) -> Num;
    fn gr_safety_align_up(x: u64, align: u64) -> Num;
    fn gr_safety_kv_row_bytes(heads: u64, width: u64, elem: u64) -> Num;
    fn gr_safety_range_inside(off: u64, len: u64, bytes: u64) -> bool;
    fn gr_safety_rows_span(start: u64, count: u64, row_bytes: u64, bytes: u64, out: &mut Rows);
    fn gr_safety_chunk_slot(pos: u64, slots: u64, chunk: u64, out: &mut ChunkSlot);
    fn gr_safety_slot_span(slot: u64, slots: u64, bytes: u64, out: &mut Rows);
    fn gr_safety_code_slots_left(total: u64, control: u64) -> u64;
    fn gr_safety_piece_len(done: u64, len: u64, piece: u64) -> u64;
}

// SAFETY, for every call of this file: the library takes plain numbers, keeps nothing and never panics.

/// As `hbm_usable`.
#[inline]
pub fn usable(total: u64, driver_base: u64, spare: u64) -> Option<u64> {
    unsafe { gr_safety_usable(total, driver_base, spare) }.get()
}

/// As `hbm_check_fit`: the margin of a plan that fits, or what it is short of.
#[inline]
pub fn fit(planned: u64, usable: u64) -> Result<u64, u64> {
    let fit = unsafe { gr_safety_fit(planned, usable) };
    if fit.fits { Ok(fit.amount) } else { Err(fit.amount) }
}

/// A margin or a shortfall as the library takes it.
#[inline]
fn parts(fit: Result<u64, u64>) -> (bool, u64) {
    match fit {
        Ok(margin) => (true, margin),
        Err(short) => (false, short),
    }
}

/// As `hbm_fit_ok`, of what `fit` answers.
#[inline]
pub fn fit_ok(fit: Result<u64, u64>) -> bool {
    let (fits, amount) = parts(fit);
    unsafe { gr_safety_fit_ok(fits, amount) }
}

/// As `hbm_fit_reconstruct_lhs`.
#[inline]
pub fn fit_lhs(fit: Result<u64, u64>, planned: u64, usable: u64) -> Option<u64> {
    let (fits, amount) = parts(fit);
    unsafe { gr_safety_fit_lhs(fits, amount, planned, usable) }.get()
}

/// As `hbm_fit_reconstruct_rhs`.
#[inline]
pub fn fit_rhs(fit: Result<u64, u64>, planned: u64, usable: u64) -> u64 {
    let (fits, amount) = parts(fit);
    unsafe { gr_safety_fit_rhs(fits, amount, planned, usable) }
}

/// As `ln_plan_bytes`.
#[inline]
pub fn plan_bytes(n: u64, lane_bytes: u64, shared: u64) -> Option<u64> {
    unsafe { gr_safety_plan_bytes(n, lane_bytes, shared) }.get()
}

/// As `ln_plan_fits`.
#[inline]
pub fn plan_fits(n: u64, lane_bytes: u64, shared: u64, usable: u64) -> Option<bool> {
    match unsafe { gr_safety_plan_fits(n, lane_bytes, shared, usable) } {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// As `ln_lanes_fit`.
#[inline]
pub fn lanes_fit(lane_bytes: u64, shared: u64, usable: u64) -> u64 {
    unsafe { gr_safety_lanes_fit(lane_bytes, shared, usable) }
}

/// As `hc_budget_fits`.
#[inline]
pub fn host_budget_fits(budget: u64, pinned: u64, available: u64) -> bool {
    unsafe { gr_safety_host_budget_fits(budget, pinned, available) }
}

/// As `hbm_ledger_empty`.
#[inline]
pub fn ledger_empty() -> Ledger {
    let mut ledger = Ledger::default();
    unsafe { gr_safety_ledger_empty(&mut ledger) };
    ledger
}

/// As `hbm_ledger_add`, with the place of the kind in `HbmCat`.
#[inline]
pub fn ledger_add(ledger: Ledger, kind: u8, bytes: u64) -> Result<Ledger, NotCharged> {
    let mut after = ledger;
    match unsafe { gr_safety_ledger_add(&ledger, kind, bytes, &mut after) } {
        0 => Ok(after),
        1 => Err(NotCharged::Past64Bits),
        _ => Err(NotCharged::NoKind),
    }
}

/// As `hbm_ledger_matches`.
#[inline]
pub fn ledger_matches(ledger: Ledger, said: Ledger) -> bool {
    unsafe { gr_safety_ledger_matches(&ledger, &said) }
}

/// As `hbm_ledger_total`, of the five kinds of bytes.
#[inline]
pub fn ledger_total(weights: u64, kv: u64, checkpoints: u64, scratch: u64, other: u64) -> Option<u64> {
    unsafe { gr_safety_ledger_total(weights, kv, checkpoints, scratch, other) }.get()
}

/// As `align_up`.
#[inline]
pub fn align_up(x: u64, align: u64) -> Option<u64> {
    unsafe { gr_safety_align_up(x, align) }.get()
}

/// As `kv_row_bytes`, with the bytes of an element in place of its format.
#[inline]
pub fn kv_row_bytes(heads: u64, width: u64, elem: u64) -> Option<u64> {
    unsafe { gr_safety_kv_row_bytes(heads, width, elem) }.get()
}

/// As `kv_range_inside`.
#[inline]
pub fn range_inside(off: u64, len: u64, bytes: u64) -> bool {
    unsafe { gr_safety_range_inside(off, len, bytes) }
}

/// As `kv_rows_span`: offset and length.
#[inline]
pub fn rows_span(start: u64, count: u64, row_bytes: u64, bytes: u64) -> Option<(u64, u64)> {
    let mut rows = Rows::default();
    unsafe { gr_safety_rows_span(start, count, row_bytes, bytes, &mut rows) };
    rows.ok.then_some((rows.off, rows.len))
}

/// As `kv_chunk_slot`: live alternating slot and intra-chunk pending row count.
#[inline]
pub fn chunk_slot(pos: u64, slots: u64, chunk: u64) -> Option<(u64, u64)> {
    let mut out = ChunkSlot::default();
    unsafe { gr_safety_chunk_slot(pos, slots, chunk, &mut out) };
    out.ok.then_some((out.slot, out.pending))
}

/// As `kv_slot_span`: offset and length of one slot in an evenly partitioned buffer.
#[inline]
pub fn slot_span(slot: u64, slots: u64, bytes: u64) -> Option<(u64, u64)> {
    let mut rows = Rows::default();
    unsafe { gr_safety_slot_span(slot, slots, bytes, &mut rows) };
    rows.ok.then_some((rows.off, rows.len))
}

/// As `code_slots_left`.
#[inline]
pub fn code_slots_left(total: u64, control: u64) -> u64 {
    unsafe { gr_safety_code_slots_left(total, control) }
}

/// As `kv_piece_len`.
#[inline]
pub fn piece_len(done: u64, len: u64, piece: u64) -> u64 {
    unsafe { gr_safety_piece_len(done, len, piece) }
}
