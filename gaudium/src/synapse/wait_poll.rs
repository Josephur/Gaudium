//! `--busy-wait <us>`: poll for the end of device work before sleeping for it.
//!
//! A wait for device work (`synStreamSynchronize`, `synEventSynchronize`) sleeps in the driver
//! until the completion interrupt wakes the thread. The runtime's query calls
//! (`synStreamQuery`, `synEventQuery`) do not sleep: they compare the completion counter the
//! driver maps into the process with the target of the work and return at once.
//!
//! With the option, a wait first polls the query call for at most the budget, then calls the
//! blocking wait as it always did. The blocking wait returns at once when the counter has
//! reached its target, and it alone decides the wait's status: a stalled, failed or reset
//! device is reported by the same call, with the same code, as without the option. The mode is
//! off by default (a budget of zero), and then no wait calls anything it did not call before.
//!
//! The decisions are verified (`verified/wait_poll.bend`): the budget ([`wait_spin_budget`]),
//! whether a wait polls ([`wait_polls`]) and what it does after each poll
//! ([`wait_after_poll`]). This file holds the option, the clock, the calls and the counters
//! that are only reported.
//!
//! The spin burns one core for as long as it lasts. A budget shorter than the work it waits
//! for buys nothing: the wait spins for the budget and then sleeps as before.
//!
//! The runtime writes two error lines to its own log for every query that finds the work
//! unfinished, which costs more than the spin saves. `LOG_LEVEL_SYN_API=5` and
//! `LOG_LEVEL_SYN_STREAM=5` in the engine's environment stop that (the runtime then logs only
//! critical lines of these two components). What the mode measured on the card is in
//! `docs/measurements/busy-wait/README.md`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::ffi::{SynStatus, SYN_BUSY, SYN_SUCCESS};
use crate::verified::{wait_after_poll, wait_polls, wait_spin_budget, WaitNext, WaitPoll};

/// The command-line option, taken before the mode: `gaudium --busy-wait 20000 --serve ...`.
pub const FLAG: &str = "--busy-wait";

/// What silences the runtime's own log lines about a query that finds the work unfinished
/// (`docs/measurements/busy-wait/README.md`). The runtime reads these variables, not the engine.
const QUIET_LOG_HINT: &str = "LOG_LEVEL_SYN_API=5 LOG_LEVEL_SYN_STREAM=5";

/// The spin budget of every wait, in microseconds (0: off).
static BUDGET_US: AtomicU64 = AtomicU64::new(0);

/// What the waits of this process did, for the log line at the end ([`summary`]).
static POLLED: AtomicU64 = AtomicU64::new(0);
static READY: AtomicU64 = AtomicU64::new(0);
static FAULT: AtomicU64 = AtomicU64::new(0);
static POLLS: AtomicU64 = AtomicU64::new(0);
static SPIN_US: AtomicU64 = AtomicU64::new(0);
static BLOCK_AFTER_READY_NS: AtomicU64 = AtomicU64::new(0);

/// Takes `--busy-wait <us>` from `args[1..]` (right after the program name) and returns the
/// budget that was asked for. Later arguments are never looked at, so a prompt or a value
/// that reads like the option stays data.
pub fn take_flag(args: &mut Vec<String>) -> Result<Option<u64>, String> {
    if args.get(1).map(String::as_str) != Some(FLAG) {
        return Ok(None);
    }
    let Some(value) = args.get(2).cloned() else {
        return Err(format!("{FLAG} needs a number of microseconds"));
    };
    let us: u64 = value
        .parse()
        .map_err(|_| format!("{FLAG} expects microseconds, got '{value}'"))?;
    args.drain(1..3);
    Ok(Some(us))
}

/// Sets the spin budget of every wait from the budget that was asked for, and returns the
/// budget in effect (the verified cap applies).
pub fn configure(asked_us: u64) -> u64 {
    let budget = wait_spin_budget(asked_us);
    BUDGET_US.store(budget, Ordering::Relaxed);
    budget
}

/// The start-log line for a budget that was asked for.
pub fn log_line(asked_us: u64, budget_us: u64) -> String {
    if budget_us == 0 {
        return format!("[gaudium] busy wait off ({FLAG} 0)");
    }
    let capped = if budget_us < asked_us {
        format!(" ({asked_us} us asked for, capped)")
    } else {
        String::new()
    };
    format!(
        "[gaudium] busy wait on ({FLAG}): every wait for the card polls for up to {budget_us} us \
         before it sleeps{capped}; the runtime logs two error lines per unfinished poll unless \
         {QUIET_LOG_HINT} is in the environment"
    )
}

/// The spin budget in effect, in microseconds.
pub fn budget_us() -> u64 {
    BUDGET_US.load(Ordering::Relaxed)
}

/// What a query call's status means for the spin.
fn classify(st: SynStatus) -> WaitPoll {
    match st {
        SYN_SUCCESS => WaitPoll::PollReady,
        SYN_BUSY => WaitPoll::PollBusy,
        _ => WaitPoll::PollFault,
    }
}

/// How a spin ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Spin {
    /// The wait did not poll.
    None,
    /// A poll said the work has finished.
    Ready,
    /// The budget ran out, or the query failed.
    GaveUp,
}

/// The spin of one wait, with the given budget: polls `query` until the verified step says to
/// block. `now_us` reads the microseconds since the wait began.
fn spin_with(
    budget: u64,
    undrained: bool,
    query: Option<&dyn Fn() -> SynStatus>,
    now_us: &dyn Fn() -> u64,
) -> (Spin, u64) {
    if !wait_polls(budget, query.is_some(), undrained) {
        return (Spin::None, 0);
    }
    // `wait_polls` refuses a wait without the query call
    let Some(query) = query else {
        return (Spin::None, 0);
    };
    let mut polls = 0u64;
    loop {
        let poll = classify(query());
        polls += 1;
        match wait_after_poll(poll, now_us(), budget) {
            WaitNext::WaitAgain => std::hint::spin_loop(),
            WaitNext::WaitBlock => {
                let end = if poll == WaitPoll::PollReady {
                    Spin::Ready
                } else {
                    Spin::GaveUp
                };
                if poll == WaitPoll::PollFault {
                    FAULT.fetch_add(1, Ordering::Relaxed);
                }
                return (end, polls);
            }
        }
    }
}

/// Runs one wait: the spin (when the mode is on), then `block`, whose status is the wait's.
/// `block` is called exactly once whatever the spin saw.
pub(crate) fn wait(
    undrained: bool,
    query: Option<&dyn Fn() -> SynStatus>,
    block: impl FnOnce() -> SynStatus,
) -> SynStatus {
    let budget = budget_us();
    let t0 = Instant::now();
    let (spin, polls) = spin_with(budget, undrained, query, &|| {
        t0.elapsed().as_micros() as u64
    });
    if spin == Spin::None {
        return block();
    }
    let spun = t0.elapsed();
    let st = block();
    POLLED.fetch_add(1, Ordering::Relaxed);
    POLLS.fetch_add(polls, Ordering::Relaxed);
    SPIN_US.fetch_add(spun.as_micros() as u64, Ordering::Relaxed);
    if spin == Spin::Ready {
        READY.fetch_add(1, Ordering::Relaxed);
        let after = t0.elapsed().saturating_sub(spun);
        BLOCK_AFTER_READY_NS.fetch_add(after.as_nanos() as u64, Ordering::Relaxed);
    }
    st
}

/// The log line for what the waits of this process did, or `None` when no wait polled.
pub fn summary() -> Option<String> {
    let polled = POLLED.load(Ordering::Relaxed);
    if polled == 0 {
        return None;
    }
    let ready = READY.load(Ordering::Relaxed);
    let polls = POLLS.load(Ordering::Relaxed);
    let spin_us = SPIN_US.load(Ordering::Relaxed);
    let after_ns = BLOCK_AFTER_READY_NS.load(Ordering::Relaxed);
    Some(format!(
        "[gaudium] busy wait: {polled} waits polled, {ready} ended in the spin, {} went on to \
         sleep ({} after a failed query); {polls} polls, {:.1} ms spinning ({:.1} us per wait); \
         the blocking call after a finished spin took {:.2} us on average",
        polled - ready,
        FAULT.load(Ordering::Relaxed),
        spin_us as f64 / 1000.0,
        spin_us as f64 / polled as f64,
        if ready == 0 { 0.0 } else { after_ns as f64 / ready as f64 / 1000.0 },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_flag_is_taken_only_from_the_front() {
        let mut args = v(&["gaudium", "--busy-wait", "20000", "--serve"]);
        assert_eq!(take_flag(&mut args), Ok(Some(20000)));
        assert_eq!(args, v(&["gaudium", "--serve"]));

        let mut later = v(&["gaudium", "--generate", "--prompt", "--busy-wait", "5"]);
        assert_eq!(take_flag(&mut later), Ok(None));
        assert_eq!(later.len(), 5);

        assert!(take_flag(&mut v(&["gaudium", "--busy-wait"])).is_err());
        assert!(take_flag(&mut v(&["gaudium", "--busy-wait", "fast"])).is_err());
        assert!(take_flag(&mut v(&["gaudium", "--busy-wait", "-1"])).is_err());
    }

    /// Today's values of what the laws leave open: the cap, and that a budget inside it is kept.
    #[test]
    fn todays_budget() {
        assert_eq!(crate::verified::wait_spin_cap_us(), 250_000);
        assert_eq!(wait_spin_budget(0), 0);
        assert_eq!(wait_spin_budget(20_000), 20_000);
        assert_eq!(wait_spin_budget(u64::MAX), 250_000);
        assert!(log_line(0, 0).contains("off"));
        assert!(log_line(300_000, 250_000).contains("capped"));
        assert!(!log_line(20_000, 20_000).contains("capped"));
        assert!(log_line(20_000, 20_000).contains("LOG_LEVEL_SYN_STREAM=5"));
    }

    #[test]
    fn statuses_map_to_polls() {
        assert_eq!(classify(SYN_SUCCESS), WaitPoll::PollReady);
        assert_eq!(classify(SYN_BUSY), WaitPoll::PollBusy);
        // synDeviceReset, synFail, synTimeout
        for st in [17, 26, 42, -1] {
            assert_eq!(classify(st), WaitPoll::PollFault);
        }
    }

    #[test]
    fn a_wait_without_a_budget_never_calls_the_query() {
        let calls = Cell::new(0u32);
        let q = || {
            calls.set(calls.get() + 1);
            SYN_SUCCESS
        };
        assert_eq!(spin_with(0, false, Some(&q), &|| 0), (Spin::None, 0));
        assert_eq!(calls.get(), 0);
        // nor without the query call, nor on a device whose drain is unconfirmed
        assert_eq!(spin_with(1000, false, None, &|| 0), (Spin::None, 0));
        assert_eq!(spin_with(1000, true, Some(&q), &|| 0), (Spin::None, 0));
        assert_eq!(calls.get(), 0);
    }

    #[test]
    fn a_spin_ends_when_the_work_does() {
        let calls = Cell::new(0u32);
        let q = || {
            calls.set(calls.get() + 1);
            if calls.get() < 5 { SYN_BUSY } else { SYN_SUCCESS }
        };
        assert_eq!(spin_with(1000, false, Some(&q), &|| 1), (Spin::Ready, 5));
    }

    #[test]
    fn a_spin_on_a_stalled_device_ends_at_the_budget() {
        // the device never finishes: every poll says busy, and the clock moves 10 us per poll
        let clock = Cell::new(0u64);
        let now = || {
            clock.set(clock.get() + 10);
            clock.get()
        };
        let (end, polls) = spin_with(1000, false, Some(&|| SYN_BUSY), &now);
        assert_eq!(end, Spin::GaveUp);
        assert_eq!(polls, 100);
    }

    #[test]
    fn a_failing_query_is_called_once() {
        let calls = Cell::new(0u32);
        let q = || {
            calls.set(calls.get() + 1);
            17 // synDeviceReset
        };
        assert_eq!(spin_with(1000, false, Some(&q), &|| 0), (Spin::GaveUp, 1));
        assert_eq!(calls.get(), 1);
    }
}
