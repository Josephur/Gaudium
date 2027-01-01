//! When a reply is ended because its logits are no numbers or because it repeats itself.
//!
//! Circuit breaker (`--circuit-breaker`): the decisions of the watchdog that ends a request whose
//! logits hold a NaN or an infinity, or whose reply has fallen into a repetition loop.
//!
//! Decisions kept here:
//!   - BF16 logit classification (`cb_classify_bf16`, `cb_logit_ok`): exponent field 255 with a
//!     non-zero mantissa is a NaN, with a zero mantissa an infinity; every other value is finite;
//!   - the repetition-loop detector (`cb_loop_step`): counts consecutive tokens whose n-gram
//!     repeats at the same period, against a threshold (0 never trips), and stays tripped;
//!   - the threshold of a loop (`cb_loop_need`): a loop must have run the asked number of whole
//!     periods and the asked span of tokens before it trips;
//!   - the guard (`cb_guard_step`): a NaN / infinity or a device fault ends the request at once;
//!     a repetition loop spends at most `max_nudges` nudges, then ends it; the end is final;
//!   - the snapshot ring (`cb_ring_slot`).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbLogitKind {
    CbFinite,
    CbInf,
    CbNan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbLoopState {
    CbLoopArmed(u64, u64),
    CbLoopTripped(u64, u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbTripReason {
    CbReasonNanInf,
    CbReasonRepLoop,
    CbReasonHang,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbGuardState {
    CbWatching(u64),
    CbNudgeActive(u64),
    CbAborted(CbTripReason),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbEvent {
    CbEvHealthy,
    CbEvNanInf,
    CbEvRepLoop,
    CbEvHang,
}

#[inline]
pub(crate) fn cb_bf16_exp(bits: u64) -> u64 {
    { let __a = { let __a = bits; let __b = 128_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }; let __b = 256_u64; if __b == 0_u64 { __a } else { __a % __b } }
}

#[inline]
pub(crate) fn cb_bf16_mant(bits: u64) -> u64 {
    { let __a = bits; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }
}

#[inline]
pub(crate) fn cb_classify_mant(is_zero_mant: bool) -> CbLogitKind {
    match is_zero_mant {
        true => CbLogitKind::CbInf,
        false => CbLogitKind::CbNan,
    }
}

#[inline]
pub(crate) fn cb_classify_exp(is_ff: bool, mant: u64) -> CbLogitKind {
    match is_ff {
        true => cb_classify_mant(((mant) == (0_u64))),
        false => CbLogitKind::CbFinite,
    }
}

#[inline]
pub(crate) fn cb_classify_fields(exp: u64, mant: u64) -> CbLogitKind {
    cb_classify_exp(((exp) == (255_u64)), mant)
}

#[inline]
pub fn cb_classify_bf16(bits: u64) -> CbLogitKind {
    cb_classify_fields(cb_bf16_exp(bits), cb_bf16_mant(bits))
}

#[inline]
pub(crate) fn cb_kind_ok(k: CbLogitKind) -> bool {
    match k {
        CbLogitKind::CbFinite => true,
        CbLogitKind::CbInf => false,
        CbLogitKind::CbNan => false,
    }
}

#[inline]
pub fn cb_logit_ok(bits: u64) -> bool {
    cb_kind_ok(cb_classify_bf16(bits))
}

#[inline]
pub(crate) fn cb_loop_pick(over: bool, ngram_hash: u64, next_s: u64) -> CbLoopState {
    match over {
        true => CbLoopState::CbLoopTripped(ngram_hash, next_s),
        false => CbLoopState::CbLoopArmed(ngram_hash, next_s),
    }
}

#[inline]
pub(crate) fn cb_loop_on_match_same(next_s: u64, ngram_hash: u64, max_repeats: u64) -> CbLoopState {
    cb_loop_pick(((max_repeats) <= (next_s)), ngram_hash, next_s)
}

#[inline]
pub(crate) fn cb_loop_on_match(same: bool, streak: u64, ngram_hash: u64, max_repeats: u64) -> CbLoopState {
    match same {
        true => cb_loop_on_match_same((1_u64).checked_add(streak).expect("a number past 64 bits"), ngram_hash, max_repeats),
        false => cb_loop_pick(((max_repeats) <= (1_u64)), ngram_hash, 1_u64),
    }
}

#[inline]
pub(crate) fn cb_loop_armed_nz(disabled: bool, last_hash: u64, streak: u64, ngram_hash: u64, max_repeats: u64) -> CbLoopState {
    match disabled {
        true => CbLoopState::CbLoopArmed(ngram_hash, 1_u64),
        false => cb_loop_on_match(((last_hash) == (ngram_hash)), streak, ngram_hash, max_repeats),
    }
}

#[inline]
pub(crate) fn cb_loop_step_armed(last_hash: u64, streak: u64, ngram_hash: u64, max_repeats: u64) -> CbLoopState {
    cb_loop_armed_nz(((max_repeats) == (0_u64)), last_hash, streak, ngram_hash, max_repeats)
}

#[inline]
pub fn cb_loop_step(st: CbLoopState, ngram_hash: u64, max_repeats: u64) -> CbLoopState {
    match st {
        CbLoopState::CbLoopTripped(trip_hash, streak) => CbLoopState::CbLoopTripped(trip_hash, streak),
        CbLoopState::CbLoopArmed(last_hash, streak) => cb_loop_step_armed(last_hash, streak, ngram_hash, max_repeats),
    }
}

/// The threshold `cb_loop_step` is given for a run of matches at period `period`: 0 (never trips)
/// when `cycles` is 0; otherwise the larger of `cycles` whole periods and `span` tokens.
#[inline]
pub(crate) fn cb_loop_need_on(on: bool, period: u64, cycles: u64, span: u64) -> u64 {
    match on {
        false => 0_u64,
        true => ((cycles).checked_mul(period).expect("a number past 64 bits")).max(span),
    }
}

#[inline]
pub fn cb_loop_need(period: u64, cycles: u64, span: u64) -> u64 {
    cb_loop_need_on(((cycles) > (0_u64)), period, cycles, span)
}

#[inline]
pub(crate) fn cb_rep_pick(can_nudge: bool, nudges: u64) -> CbGuardState {
    match can_nudge {
        true => CbGuardState::CbNudgeActive((1_u64).checked_add(nudges).expect("a number past 64 bits")),
        false => CbGuardState::CbAborted(CbTripReason::CbReasonRepLoop),
    }
}

#[inline]
pub(crate) fn cb_guard_step_live(nudges: u64, ev: CbEvent, max_nudges: u64) -> CbGuardState {
    match ev {
        CbEvent::CbEvHealthy => CbGuardState::CbWatching(nudges),
        CbEvent::CbEvNanInf => CbGuardState::CbAborted(CbTripReason::CbReasonNanInf),
        CbEvent::CbEvHang => CbGuardState::CbAborted(CbTripReason::CbReasonHang),
        CbEvent::CbEvRepLoop => cb_rep_pick(((nudges) < (max_nudges)), nudges),
    }
}

#[inline]
pub fn cb_guard_step(st: CbGuardState, ev: CbEvent, max_nudges: u64) -> CbGuardState {
    match st {
        CbGuardState::CbAborted(reason) => CbGuardState::CbAborted(reason),
        CbGuardState::CbWatching(nudges) => cb_guard_step_live(nudges, ev, max_nudges),
        CbGuardState::CbNudgeActive(nudges) => cb_guard_step_live(nudges, ev, max_nudges),
    }
}

/// Snapshot ring slot index for sequence `seq` in a ring of `cap` slots.
#[inline]
pub fn cb_ring_slot(seq: u64, cap: u64) -> u64 {
    { let __a = seq; let __b = cap; if __b == 0_u64 { __a } else { __a % __b } }
}
