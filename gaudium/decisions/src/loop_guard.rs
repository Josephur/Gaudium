//! When the server cuts a reply that repeats itself.
//!
//! The guard reads only the reply's own tokens, in order. Two runs that generate the same tokens
//! are therefore cut at the same token, whatever the decode method, the draft width or the lane.
//! The search itself (the history window, one run per period) is host code with Rust tests against
//! a plain reference.

/// The guard watches a request that asks for at least one repeat (`repeats` 0 = the guard is off).
#[inline]
pub fn lg_watches(repeats: u64) -> bool {
    ((repeats) > (0_u64))
}

/// The run of one period after a token. `same`: the token equals the token one period before it.
#[inline]
pub fn lg_run_step(run: u64, same: bool) -> u64 {
    match same {
        true => (1_u64).checked_add(run).expect("a number past 64 bits"),
        false => 0_u64,
    }
}

/// A run has reached the threshold of its period (`need`, from `cb_loop_need`: 0 = never).
#[inline]
pub fn lg_run_trips(run: u64, need: u64) -> bool {
    ((((need) > (0_u64))) && (((need) <= (run))))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LgState {
    LgWatch,
    LgCut,
}

/// The guard of a generation that begins: it has read no token.
#[inline]
pub fn lg_begin() -> LgState {
    LgState::LgWatch
}

#[inline]
pub fn lg_is_cut(st: LgState) -> bool {
    match st {
        LgState::LgWatch => false,
        LgState::LgCut => true,
    }
}

#[inline]
pub(crate) fn lg_step_watch(trips: bool) -> LgState {
    match trips {
        true => LgState::LgCut,
        false => LgState::LgWatch,
    }
}

/// Does the guard read the token it is handed (does the token count for the runs)? `stopped`: the
/// generation had ended before this token (its parser met a stop string or the call limit), and
/// the launch that carried the end still delivers the token. (After the cut nothing is read
/// either: that only saves work, the token is dropped whatever the runs say.)
#[inline]
pub fn lg_reads(st: LgState, stopped: bool) -> bool {
    match st {
        LgState::LgCut => false,
        LgState::LgWatch => (!(stopped)),
    }
}

/// The guard after a token it was handed. `trips`: the guard read the token and a run tripped
/// with it.
#[inline]
pub fn lg_step(st: LgState, trips: bool) -> LgState {
    match st {
        LgState::LgCut => LgState::LgCut,
        LgState::LgWatch => lg_step_watch(trips),
    }
}
