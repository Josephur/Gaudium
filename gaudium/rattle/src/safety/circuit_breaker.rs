//! The circuit breaker, as `rt/src/safety/circuit_breaker.rt` decides it.
use super::Num;

/// The loop detector as the library numbers it: `state` 0 armed, 1 tripped.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Loop {
    pub state: u8,
    pub period: u64,
    pub streak: u64,
}

/// The guard as the library numbers it: `kind` 0 watching and 1 nudged with the nudges in `value`, 2 ended with the
/// event that ended it (1 a NaN or an infinity, 2 a loop, 3 a fault).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Guard {
    pub kind: u8,
    pub value: u64,
}

/// Where a reply got to.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Replay {
    /// The tokens that got a verdict.
    pub steps: usize,
    /// The token behind them would take a count past 64 bits.
    pub no_count: bool,
    pub guard: Guard,
    pub detector: Loop,
}

extern "C" {
    fn gr_safety_cb_kind(bits: u64) -> u8;
    fn gr_safety_cb_first_bad(row: *const u16, n: usize) -> usize;
    fn gr_safety_cb_loop_need(period: u64, cycles: u64, span: u64) -> Num;
    fn gr_safety_cb_loop_step(tripped: bool, last: u64, streak: u64, period: u64, need: u64) -> Loop;
    fn gr_safety_cb_guard_step(kind: u8, value: u64, ev: u8, max_nudges: u64) -> Guard;
    fn gr_safety_cb_ring_slot(seq: u64, cap: u64) -> u64;
    fn gr_safety_cb_guard_table(max_nudges: u64, out: *mut u8, room: usize);
    #[allow(clippy::too_many_arguments)]
    fn gr_safety_cb_replay(periods: *const u64, n: usize, cycles: u64, span: u64, max_nudges: u64, out: *mut u8, room: usize, replay: *mut Replay);
}

// SAFETY, where nothing else is said: the library takes plain numbers, keeps nothing and never panics.

/// As `cb_classify_bf16`: 0 a number, 1 an infinity, 2 a NaN.
#[inline]
pub fn kind_of(bits: u64) -> u8 {
    unsafe { gr_safety_cb_kind(bits) }
}

/// Where the first logit of a row is that is no number.
#[inline]
pub fn first_bad(row: &[u16]) -> Option<usize> {
    // SAFETY: the library reads the row during the call.
    let at = unsafe { gr_safety_cb_first_bad(row.as_ptr(), row.len()) };
    (at < row.len()).then_some(at)
}

/// As `cb_loop_need`.
#[inline]
pub fn loop_need(period: u64, cycles: u64, span: u64) -> Option<u64> {
    unsafe { gr_safety_cb_loop_need(period, cycles, span) }.get()
}

/// As `cb_loop_step`. None: the streak does not fit 64 bits.
#[inline]
pub fn loop_step(detector: Loop, period: u64, need: u64) -> Option<Loop> {
    let next = unsafe { gr_safety_cb_loop_step(detector.state == 1, detector.period, detector.streak, period, need) };
    (next.state < 2).then_some(next)
}

/// As `cb_guard_step`, with the events numbered in their order.
#[inline]
pub fn guard_step(guard: Guard, ev: u8, max_nudges: u64) -> Guard {
    unsafe { gr_safety_cb_guard_step(guard.kind, guard.value, ev, max_nudges) }
}

/// As `cb_ring_slot`.
#[inline]
pub fn ring_slot(seq: u64, cap: u64) -> u64 {
    unsafe { gr_safety_cb_ring_slot(seq, cap) }
}

/// The number of a guard's state in [`guard_table`]: 1 to 3 ended by that event, `4 + 2 * n` watching after `n`
/// nudges, `5 + 2 * n` nudged.
#[inline]
pub fn guard_number(guard: Guard) -> u8 {
    let n = match guard.kind {
        2 => guard.value,
        0 => guard.value.saturating_mul(2).saturating_add(4),
        1 => guard.value.saturating_mul(2).saturating_add(5),
        _ => 0,
    };
    n.min(255) as u8
}

/// The states that a guard with at most `max_nudges` nudges can be in, by number.
#[inline]
pub fn guard_states(max_nudges: u64) -> usize {
    (max_nudges.min(124) as usize + 1) * 2 + 4
}

/// The guard as a table: entry `4 * s + ev` is the number of the state after event `ev` in state number `s`, for
/// every state of [`guard_states`].
#[inline]
pub fn guard_table(max_nudges: u64) -> Vec<u8> {
    let mut table = vec![0; guard_states(max_nudges) * 4];
    // SAFETY: the library writes at most the bytes of the table.
    unsafe { gr_safety_cb_guard_table(max_nudges, table.as_mut_ptr(), table.len()) };
    table
}

/// A whole reply, token `i` repeating it at `periods[i]`: the verdict of each token (0 go on, 1 a nudge, 2 the end)
/// up to the one that ends the request, and where the guard and the detector are then.
#[inline]
pub fn replay(periods: &[u64], cycles: u64, span: u64, max_nudges: u64) -> (Vec<u8>, Replay) {
    let (mut verdicts, mut replay) = (vec![0; periods.len()], Replay::default());
    // SAFETY: the library reads the periods, writes at most as many verdicts as there are periods, and all of `replay`.
    unsafe { gr_safety_cb_replay(periods.as_ptr(), periods.len(), cycles, span, max_nudges, verdicts.as_mut_ptr(), verdicts.len(), &mut replay) };
    verdicts.truncate(replay.steps);
    (verdicts, replay)
}
