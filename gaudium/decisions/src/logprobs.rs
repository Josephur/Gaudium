//! Log probabilities of tokens: how many alternatives are allowed and where their rows lie.

/// Most alternatives one token may report (the OpenAI `top_logprobs` range is 0..20).
#[inline]
pub fn lp_top_cap() -> u64 {
    20_u64
}

/// A request's `top_logprobs` is accepted.
#[inline]
pub fn lp_top_ok(n: u64) -> bool {
    ((n) <= (lp_top_cap()))
}

/// Alternatives reported for one token: `req` asked for, `support` tokens in the distribution the
/// token was drawn from.
#[inline]
pub fn lp_top_count(req: u64, support: u64) -> u64 {
    ((req).min(lp_top_cap())).min(support)
}

/// First byte of row `i` in a copy of a launch's logits rows (`rb` bytes per row).
#[inline]
pub fn lp_row_start(i: u64, rb: u64) -> u64 {
    (i).checked_mul(rb).expect("a number past 64 bits")
}

/// Bytes of a copy of `t` logits rows.
#[inline]
pub fn lp_copy_bytes(t: u64, rb: u64) -> u64 {
    (t).checked_mul(rb).expect("a number past 64 bits")
}

/// Bytes of a host slot that holds `cap` logits rows.
#[inline]
pub fn lp_slot_bytes(cap: u64, rb: u64) -> u64 {
    (cap).checked_mul(rb).expect("a number past 64 bits")
}

/// A copy of `t` rows may go into a slot of `cap` rows.
#[inline]
pub fn lp_copy_fits(t: u64, cap: u64) -> bool {
    ((t) <= (cap))
}

/// Rows of each slot of the host ring: the widest verify launch (`blk` rows, 0 without a drafter)
/// and the one-row steps of the non-speculative loop. Sized once, when the model loads.
#[inline]
pub fn lp_ring_rows(blk: u64) -> u64 {
    (1_u64).max(blk)
}

/// Bytes of the host ring: one slot of `cap` rows per launch parity.
#[inline]
pub fn lp_ring_bytes(cap: u64, rb: u64) -> u64 {
    (lp_slot_bytes(cap, rb)).checked_add(lp_slot_bytes(cap, rb)).expect("a number past 64 bits")
}

/// First byte of slot `p` (the launch parity) in the host ring.
#[inline]
pub fn lp_slot_start(p: u64, cap: u64, rb: u64) -> u64 {
    (p).checked_mul(lp_slot_bytes(cap, rb)).expect("a number past 64 bits")
}

/// A copy of `t` rows may go into slot `p` of a ring of `cap`-row slots.
#[inline]
pub fn lp_slot_ok(p: u64, t: u64, cap: u64) -> bool {
    ((((p) < (2_u64))) && (lp_copy_fits(t, cap)))
}

/// A copy of `t` rows (`rb` bytes each) may be read from a device logits buffer of `src` bytes.
#[inline]
pub fn lp_src_fits(t: u64, rb: u64, src: u64) -> bool {
    ((lp_copy_bytes(t, rb)) <= (src))
}

/// Rows of a step read for its `used` emitted tokens (`t` rows computed).
#[inline]
pub fn lp_step_rows(used: u64, t: u64) -> u64 {
    (used).min(t)
}

/// The request keeps the decode path it would take without the readout (`False`: it runs the
/// non-speculative path, whose tokens are the reference every path equals). `want`: the request
/// asks for log-probabilities; `readout`: the path reads its rows out.
#[inline]
pub fn lp_path_keeps(want: bool, readout: bool) -> bool {
    (((!(want))) || (readout))
}
