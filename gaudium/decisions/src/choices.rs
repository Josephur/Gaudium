//! Chat completions with several choices: how many are allowed, their seeds, and when the request ends.

use crate::List;

/// May a request ask for `n` choices, with at most `max` allowed? (The command line's bound
/// `--max-choices` is checked by the same rule against the largest bound the server takes.)
#[inline]
pub fn ch_n_ok(n: u64, max: u64) -> bool {
    ((((n) > (0_u64))) && (((n) <= (max))))
}

/// How many generations `n` choices take. A greedy request's choices are one stream (the engine
/// is token-identical to its own greedy run whatever runs beside it), so it runs once and every
/// choice is a copy of it; every sampled choice is a generation of its own, with a seed of its own.
#[inline]
pub fn ch_runs(n: u64, greedy: bool) -> u64 {
    match greedy {
        true => (n).min(1_u64),
        false => n,
    }
}

/// The generation choice `c` reads, of the `runs` the request's choices take: choice `c` reads
/// its own when there is one, and the generations take turns among the choices past them (a greedy
/// request's one generation is every choice's).
#[inline]
pub fn ch_run_of(c: u64, runs: u64) -> u64 {
    { let __a = c; let __b = runs; if __b == 0_u64 { __a } else { __a % __b } }
}

#[inline]
pub fn ch_seed_top() -> u64 {
    ((4294967295_u64).checked_mul(4294967295_u64).expect("a number past 64 bits")).checked_add((2_u64).checked_mul(4294967295_u64).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// The seed of choice `i` when `room` is how far the request's `seed` may count up before it passes
/// the top seed and `fits` says whether `i` is within it: past the top it wraps to 0. It never adds
/// past the top, so the emitted Rust cannot overflow.
#[inline]
pub fn ch_seed_from(seed: u64, i: u64, room: u64, fits: bool) -> u64 {
    match fits {
        true => (seed).checked_add(i).expect("a number past 64 bits"),
        false => ((i).saturating_sub(room)).saturating_sub(1_u64),
    }
}

/// The seed choice `i` of a request whose seed is `seed` runs with, seeds running from 0 to `top`:
/// the request's seed counted up by `i`, wrapping past `top` to 0 (`seed + i` modulo `top + 1`).
#[inline]
pub fn ch_choice_seed(seed: u64, i: u64, top: u64) -> u64 {
    ch_seed_from(seed, i, (top).saturating_sub(seed), ((i) <= ((top).saturating_sub(seed))))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChGroup {
    ChGroup(u64, u64, bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChEvent {
    ChRunEnded,
    ChCancelAll,
}

/// The group of a request that started `runs` generations.
#[inline]
pub fn ch_new(runs: u64) -> ChGroup {
    ChGroup::ChGroup(runs, 0_u64, false)
}

/// ChRunEnded   one generation delivered its end (an end past the group's count is ignored)
/// ChCancelAll  the request was cancelled: every generation is told to stop
#[inline]
pub fn ch_step(g: ChGroup, ev: ChEvent) -> ChGroup {
    match g {
        ChGroup::ChGroup(r, e, c) => match ev {
        ChEvent::ChRunEnded => ChGroup::ChGroup(r, ((1_u64).checked_add(e).expect("a number past 64 bits")).min(r), c),
        ChEvent::ChCancelAll => ChGroup::ChGroup(r, e, true),
    },
    }
}

/// The request is over: every generation it started delivered its end.
#[inline]
pub fn ch_done(g: ChGroup) -> bool {
    match g {
        ChGroup::ChGroup(r, e, c) => ((r) <= (e)),
    }
}

#[inline]
pub fn ch_ended(g: ChGroup) -> u64 {
    match g {
        ChGroup::ChGroup(r, e, c) => e,
    }
}

#[inline]
pub fn ch_cancelled(g: ChGroup) -> bool {
    match g {
        ChGroup::ChGroup(r, e, c) => c,
    }
}

/// The number of generations the group waits for: the count it was started with.
#[inline]
pub fn ch_expected(g: ChGroup) -> u64 {
    match g {
        ChGroup::ChGroup(r, e, c) => r,
    }
}

/// The group after the events `evs`, in order: what the caller's `ch_step` calls, one per event it
/// delivers to the group, make of `g`.
#[inline]
pub fn ch_steps(evs: List<ChEvent>, g: ChGroup) -> ChGroup {
    match evs {
        List::Nil => g,
        List::Con(ev, __rb_box0) => { let rest = *__rb_box0; ch_steps(rest, ch_step(g, ev)) },
    }
}

/// How many of the events `evs` are ends of a generation.
#[inline]
pub fn ch_ends_in(evs: List<ChEvent>) -> u64 {
    match evs {
        List::Nil => 0_u64,
        List::Con(ev, __rb_box0) => { let rest = *__rb_box0; match ev {
        ChEvent::ChRunEnded => (1_u64).checked_add(ch_ends_in(rest.clone())).expect("a number past 64 bits"),
        ChEvent::ChCancelAll => ch_ends_in(rest.clone()),
    } },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChEnd {
    ChEndOk,
    ChEndFailed,
}

/// `failed`: generations that ended with an error.
#[inline]
pub fn ch_end(failed: u64) -> ChEnd {
    match failed {
        0_u64 => ChEnd::ChEndOk,
        __rb_n0 @ 1_u64..=u64::MAX => { let f = __rb_n0 - 1_u64; ChEnd::ChEndFailed },
    }
}

#[inline]
pub fn ch_end_ok(e: ChEnd) -> bool {
    match e {
        ChEnd::ChEndOk => true,
        ChEnd::ChEndFailed => false,
    }
}

/// Whether a request with `n` choices may carry a thinking budget. A budgeted reply whose
/// reasoning reaches the budget is cut and resumed as a second generation (the prompt, the kept
/// reasoning and the end-of-thinking marker); unless that resume runs for each choice on its own
/// (`per_choice`), a request with more than one choice and a budget is refused. `budgeted`: the
/// request's budget is applied.
#[inline]
pub fn ch_think_ok(n: u64, budgeted: bool, per_choice: bool) -> bool {
    (!(((((budgeted) && (((n) > (1_u64))))) && ((!(per_choice))))))
}
