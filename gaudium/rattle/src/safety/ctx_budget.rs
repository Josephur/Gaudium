//! Context-budget split decisions, as `rt/src/safety/ctx_budget.rt` proves and computes them.

/// Raw result of `gr_safety_ctx_budget_split`:
/// `status` 0 = single slot, 1 = exact multi-slot split, 2 = uneven multi-slot split,
/// 3 = total below one chunk per slot, 4 = zero chunk size.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Split {
    pub status: u8,
    pub has_above: bool,
    pub has_min_budget: bool,
    pub per_slot: u64,
    pub used: u64,
    pub unused: u64,
    pub above: u64,
    pub min_budget: u64,
}

extern "C" {
    fn gr_safety_ctx_budget_split(total: u64, slots: u64, chunk: u64, out: *mut Split);
}

/// Splits `total` tokens across `slots` in whole chunks of `chunk`.
#[inline]
pub fn split(total: u64, slots: u64, chunk: u64) -> Split {
    let mut out = Split::default();
    // SAFETY: plain integer arguments and a valid writable `Split` stack slot; the library never panics.
    unsafe { gr_safety_ctx_budget_split(total, slots, chunk, &mut out) };
    out
}
