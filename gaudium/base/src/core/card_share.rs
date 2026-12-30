//! The server as a member of the card queue (`docs/card-sharing.md`): its membership state and
//! its idle rules.
//!
//! Every decision is the decision crate's (`gaudium/decisions/src/card_share.rs`). [`CardMember`] holds the
//! state and changes it only through `cs_step`; each transition says what the shell must do
//! (start or stop the waiter, open the device, give the lock back) through the verified
//! `cs_joins_queue`, `cs_leaves_queue`, `cs_starts_open` and `cs_unlocks`; `cs_may_open` says
//! whether the device may be opened in the current state. [`wants_ticket`] and [`abandons_open`]
//! say when the server queues, leaves the queue or gives an unused grant back; [`idle_releases`]
//! is `cs_idle_action`.

use crate::decisions::{
    cs_abandons_open, cs_device_free, cs_granted, cs_has_ticket, cs_has_turn, cs_holds_lock,
    cs_idle_action, cs_joins_queue, cs_leaves_queue, cs_lock_lost, cs_may_load, cs_may_open,
    cs_may_reopen, cs_may_unlock, cs_release_done, cs_starts_open, cs_step, cs_ticket_known,
    cs_unlocks, cs_wants_ticket, CsAction, CsEvent, CsState,
};

/// What one transition asks of the shell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Effects {
    /// Start the waiter (a ticket goes into the queue).
    pub join_queue: bool,
    /// Stop the waiter (its ticket leaves the queue).
    pub leave_queue: bool,
    /// Give the queue's lock back.
    pub unlock: bool,
    /// Open the device (load the engine): the queue has just granted the card.
    pub open: bool,
}

/// The server's place in the card queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CardMember {
    state: CsState,
}

impl Default for CardMember {
    fn default() -> Self {
        Self::new()
    }
}

impl CardMember {
    pub const fn new() -> Self {
        Self {
            state: CsState::CsOff,
        }
    }

    pub const fn state(&self) -> CsState {
        self.state
    }

    /// Takes `ev` and returns what the transition asks of the shell.
    pub fn apply(&mut self, ev: CsEvent) -> Effects {
        let s = self.state;
        let fx = Effects {
            join_queue: cs_joins_queue(s, ev),
            leave_queue: cs_leaves_queue(s, ev),
            unlock: cs_unlocks(s, ev),
            open: cs_starts_open(s, ev),
        };
        self.state = cs_step(s, ev);
        fx
    }

    /// The device may be opened now (the queue granted the card and the engine is to load).
    pub fn may_open(&self) -> bool {
        cs_may_open(self.state)
    }

    /// The engine may load now: the turn to open, the server not closing, the device free.
    pub fn may_load(&self, c: Closing, active: bool, in_release: bool) -> bool {
        cs_may_load(self.state, c.parked, c.stopping, c.lost, active, in_release)
    }

    /// A held server may load another model without queueing again: not closing, the device free.
    pub fn may_reopen(&self, c: Closing, active: bool, in_release: bool) -> bool {
        cs_may_reopen(self.state, c.parked, c.stopping, c.lost, active, in_release)
    }

    /// The server has the card's turn: the engine may load, or is loaded.
    pub fn has_turn(&self) -> bool {
        cs_has_turn(self.state)
    }

    /// The queue's lock may be given back now: it ends the release, and the device is free.
    pub fn may_unlock(&self, free: bool) -> bool {
        cs_may_unlock(self.state, free)
    }

    pub fn has_ticket(&self) -> bool {
        cs_has_ticket(self.state)
    }

    pub fn holds_lock(&self) -> bool {
        cs_holds_lock(self.state)
    }

    /// The state's name in the engine endpoint and the logs.
    pub fn name(&self) -> &'static str {
        state_name(self.state)
    }
}

pub fn state_name(s: CsState) -> &'static str {
    match s {
        CsState::CsOff => "off",
        CsState::CsQueued => "queued",
        CsState::CsOpening => "opening",
        CsState::CsHeld => "held",
        CsState::CsYielding => "yielding",
        CsState::CsStuck => "stuck",
    }
}

/// Why a server takes the card no more: it is parked, it stops, or its lock was lost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Closing {
    pub parked: bool,
    pub stopping: bool,
    pub lost: bool,
}

/// The server wants a ticket in the queue: `wanted` requests wait for the card, and it is not in
/// the pause after a refusal (`blocked`), not still ending its last waiter (`leaving`), not parked
/// and not stopping. A queued server that no longer wants one leaves the queue.
pub fn wants_ticket(
    wanted: u64,
    blocked: bool,
    leaving: bool,
    parked: bool,
    stopping: bool,
) -> bool {
    cs_wants_ticket(wanted, blocked, leaving, parked, stopping)
}

/// The device is free: no compute context (`active`) and none being released.
pub fn device_free(active: bool, in_release: bool) -> bool {
    cs_device_free(active, in_release)
}

/// The waiter ended with the grant: its exit says so, or the queue lists this server as holder.
pub fn granted(exit_ok: bool, listed: bool) -> bool {
    cs_granted(exit_ok, listed)
}

/// A ticket file stands for a waiter: it is written up to its closing line (`closed`), names an owner and has a
/// process number (`None`: none that can be read).
pub fn ticket_known(closed: bool, owner: &str, pid: Option<u32>) -> bool {
    cs_ticket_known(closed, owner.len() as u64, pid.is_some())
}

/// A release is complete: the queue no longer lists this server as holder.
pub fn release_done(free: bool, listed: bool) -> bool {
    cs_release_done(free, listed)
}

/// The lock is lost: it was not renewed and the queue does not list this server as holder.
pub fn lock_lost(renewed: bool, listed: bool) -> bool {
    cs_lock_lost(renewed, listed)
}

/// A grant that no load uses is given back: at once when the server is closing, else `grace_s`
/// after it came when no request waits.
pub fn abandons_open(loading: bool, wanted: u64, since_s: u64, grace_s: u64, c: Closing) -> bool {
    cs_abandons_open(
        loading, wanted, since_s, grace_s, c.parked, c.stopping, c.lost,
    )
}

/// The idle rules' limits, in seconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdleLimits {
    /// Idle time after which a waiting job gets the card (`--idle-yield`).
    pub yield_s: u64,
    /// The shorter pause that is enough once the oldest waiter has waited `fair_s`
    /// (`--card-fair-pause`).
    pub pause_s: u64,
    /// How long the oldest waiter waits before `pause_s` applies (`--card-fair-wait`; 0: off).
    pub fair_s: u64,
    /// Idle time after which the card is released with nobody waiting (`--idle-release`; 0:
    /// never).
    pub release_s: u64,
    /// How long the oldest waiter waits before the card goes back between two requests, whatever
    /// the pause (`--card-fair-max-wait`; 0: off).
    pub max_wait_s: u64,
}

impl IdleLimits {
    /// The rule of a server outside the queue: release after `idle_park_s` idle seconds,
    /// whoever waits (it does not know).
    pub const fn release_only(idle_park_s: u64) -> Self {
        Self {
            yield_s: idle_park_s,
            pause_s: idle_park_s,
            fair_s: 0,
            release_s: idle_park_s,
            max_wait_s: 0,
        }
    }
}

/// What the idle rules look at now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IdleFacts {
    /// Requests running.
    pub active: u64,
    /// Admitted requests that wait for their turn: busy like `active`, except once the max wait
    /// is due.
    pub queued: u64,
    /// The hold switch.
    pub hold: bool,
    /// An explicit park is asked for.
    pub park: bool,
    /// Other tickets in the queue.
    pub waiters: u64,
    /// Seconds since the last request ended.
    pub idle_s: u64,
    /// Seconds the oldest waiting job has waited.
    pub waited_s: u64,
}

/// The oldest waiting job has waited `--card-fair-max-wait`: no request starts until the card has
/// gone back, which it does as soon as nothing runs, whatever the pause and the requests that wait.
// Proved of its twin in `rattle/rt/src/safety/card_queue.rt`: due only for a holder without hold, with a waiter, a
// max wait set (> 0) and reached. Then the card goes back exactly when no request runs.
pub fn max_wait_due(st: CsState, f: &IdleFacts, l: &IdleLimits) -> bool {
    st == CsState::CsHeld && !f.hold && f.waiters > 0 && l.max_wait_s > 0 && f.waited_s >= l.max_wait_s
}

/// The idle rules say: release the card now.
pub fn idle_releases(st: CsState, f: &IdleFacts, l: &IdleLimits) -> bool {
    if max_wait_due(st, f, l) {
        // the verified rules with no pause needed: a fair wait that is due (waited_s >= 1 here)
        // and a pause of 0; the requests that wait for their turn do not count
        let now = IdleLimits {
            pause_s: 0,
            fair_s: 1,
            ..*l
        };
        return idle_action(st, f.active, f, &now);
    }
    idle_action(st, f.active.saturating_add(f.queued), f, l)
}

fn idle_action(st: CsState, active: u64, f: &IdleFacts, l: &IdleLimits) -> bool {
    cs_idle_action(
        st,
        active,
        f.hold,
        f.park,
        f.waiters,
        f.idle_s,
        f.waited_s,
        l.yield_s,
        l.pause_s,
        l.fair_s,
        l.release_s,
    ) == CsAction::CsRelease
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(m: &mut CardMember, evs: &[CsEvent]) -> Vec<Effects> {
        evs.iter().map(|e| m.apply(*e)).collect()
    }

    #[test]
    fn device_lock_and_grant_facts() {
        assert!(device_free(false, false));
        assert!(!device_free(true, false) && !device_free(false, true));
        let mut m = CardMember::new();
        let run = Closing::default();
        let closing = [
            Closing {
                parked: true,
                ..run
            },
            Closing {
                stopping: true,
                ..run
            },
            Closing { lost: true, ..run },
        ];
        assert!(!m.may_load(run, false, false), "no grant");
        m.apply(CsEvent::CsEvWant);
        m.apply(CsEvent::CsEvGranted);
        assert!(m.may_load(run, false, false) && !m.may_reopen(run, false, false));
        assert!(!m.may_load(run, true, false) && !m.may_load(run, false, true));
        for c in closing {
            assert!(!m.may_load(c, false, false), "{c:?}");
        }
        m.apply(CsEvent::CsEvLoaded);
        assert!(m.may_reopen(run, false, false) && !m.may_load(run, false, false));
        assert!(!m.may_reopen(run, true, false) && !m.may_reopen(run, false, true));
        for c in closing {
            assert!(!m.may_reopen(c, false, false), "{c:?}");
        }
        assert!(granted(true, false) && granted(false, true) && !granted(false, false));
        // a lock broken from outside is released whatever is on the device now
        assert!(release_done(true, false) && release_done(false, false));
        assert!(!release_done(true, true) && !release_done(false, true));
        assert!(lock_lost(false, false) && !lock_lost(false, true) && !lock_lost(true, false));
    }

    #[test]
    fn a_request_queues_loads_and_releases_through_the_device_check() {
        let mut m = CardMember::new();
        let fx = run(&mut m, &[CsEvent::CsEvWant]);
        assert!(fx[0].join_queue && m.has_ticket() && !m.may_open());
        let fx = run(&mut m, &[CsEvent::CsEvGranted]);
        assert!(fx[0].leave_queue && fx[0].open && m.may_open() && m.holds_lock());
        assert!(m.has_turn());
        run(&mut m, &[CsEvent::CsEvLoaded, CsEvent::CsEvYield]);
        assert_eq!(m.name(), "yielding");
        assert!(!m.has_turn() && m.may_unlock(true) && !m.may_unlock(false));
        let fx = run(&mut m, &[CsEvent::CsEvReleased]);
        assert!(fx[0].unlock && m.state() == CsState::CsOff && !m.holds_lock());
    }

    #[test]
    fn a_device_still_held_after_the_drop_keeps_the_lock_until_a_check_passes() {
        let mut m = CardMember::new();
        run(
            &mut m,
            &[
                CsEvent::CsEvWant,
                CsEvent::CsEvGranted,
                CsEvent::CsEvLoaded,
                CsEvent::CsEvYield,
            ],
        );
        let fx = run(&mut m, &[CsEvent::CsEvReleaseStuck]);
        assert!(!fx[0].unlock && m.name() == "stuck" && m.holds_lock());
        // a request while stuck neither queues nor opens
        let fx = run(&mut m, &[CsEvent::CsEvWant]);
        assert!(!fx[0].join_queue && !m.may_open());
        let fx = run(&mut m, &[CsEvent::CsEvRecheck, CsEvent::CsEvReleased]);
        assert!(!fx[0].unlock && fx[1].unlock && m.state() == CsState::CsOff);
    }

    #[test]
    fn a_model_switch_keeps_the_lock_and_reopens() {
        let mut m = CardMember::new();
        run(
            &mut m,
            &[CsEvent::CsEvWant, CsEvent::CsEvGranted, CsEvent::CsEvLoaded],
        );
        let fx = run(&mut m, &[CsEvent::CsEvReopen]);
        assert!(fx[0].open && !fx[0].unlock && !fx[0].join_queue && m.may_open());
        // a reopen is not a way back in from outside the lock
        let mut off = CardMember::new();
        let fx = run(&mut off, &[CsEvent::CsEvReopen]);
        assert!(!fx[0].open && off.state() == CsState::CsOff);
    }

    #[test]
    fn a_grant_after_the_cancel_is_given_back_without_opening() {
        let mut m = CardMember::new();
        let fx = run(&mut m, &[CsEvent::CsEvWant, CsEvent::CsEvCancel]);
        assert!(fx[1].leave_queue && m.state() == CsState::CsOff);
        let fx = run(&mut m, &[CsEvent::CsEvGranted]);
        assert!(!fx[0].open && !m.may_open() && m.holds_lock() && m.name() == "yielding");
        let fx = run(&mut m, &[CsEvent::CsEvReleased]);
        assert!(fx[0].unlock);
    }

    #[test]
    fn a_refused_ticket_leaves_the_queue_and_a_failed_load_releases() {
        let mut m = CardMember::new();
        let fx = run(&mut m, &[CsEvent::CsEvWant, CsEvent::CsEvRefused]);
        assert!(fx[1].leave_queue && m.state() == CsState::CsOff);
        run(
            &mut m,
            &[
                CsEvent::CsEvWant,
                CsEvent::CsEvGranted,
                CsEvent::CsEvLoadFailed,
            ],
        );
        assert_eq!(m.name(), "yielding");
    }

    #[test]
    fn a_ticket_needs_a_waiting_request_and_a_server_that_runs() {
        assert!(wants_ticket(1, false, false, false, false));
        assert!(!wants_ticket(0, false, false, false, false));
        assert!(
            !wants_ticket(3, true, false, false, false),
            "the pause after a refusal"
        );
        assert!(!wants_ticket(3, false, true, false, false), "still leaving");
        assert!(!wants_ticket(3, false, false, true, false), "parked");
        assert!(!wants_ticket(3, false, false, false, true), "stopping");
    }

    #[test]
    fn an_unused_grant_goes_back_after_the_grace() {
        let run = Closing::default();
        assert!(!abandons_open(false, 0, 4, 5, run));
        assert!(abandons_open(false, 0, 5, 5, run));
        assert!(!abandons_open(true, 0, 99, 5, run), "a load runs");
        assert!(!abandons_open(false, 1, 99, 5, run), "a request waits");
        for c in [
            Closing {
                parked: true,
                ..run
            },
            Closing {
                stopping: true,
                ..run
            },
            Closing { lost: true, ..run },
        ] {
            assert!(abandons_open(false, 1, 0, 5, c), "{c:?}");
            assert!(!abandons_open(true, 1, 0, 5, c), "a load runs: {c:?}");
        }
    }

    // today's values of the idle rules (the laws bound them; these pin the chosen formula)
    #[test]
    fn idle_rules_today() {
        let l = IdleLimits {
            yield_s: 60,
            pause_s: 10,
            fair_s: 600,
            release_s: 1800,
            max_wait_s: 0,
        };
        let held = CsState::CsHeld;
        let f = |idle_s, waiters, waited_s| IdleFacts {
            idle_s,
            waiters,
            waited_s,
            ..Default::default()
        };
        assert!(!idle_releases(held, &f(59, 1, 0), &l));
        assert!(idle_releases(held, &f(60, 1, 0), &l));
        assert!(!idle_releases(held, &f(9, 1, 600), &l));
        assert!(idle_releases(held, &f(10, 1, 600), &l));
        assert!(!idle_releases(held, &f(1799, 0, 0), &l));
        assert!(idle_releases(held, &f(1800, 0, 0), &l));
        let off = IdleLimits { release_s: 0, ..l };
        assert!(!idle_releases(held, &f(1 << 40, 0, 0), &off));
        let busy = IdleFacts {
            active: 1,
            park: true,
            ..f(1 << 20, 3, 1 << 20)
        };
        assert!(!idle_releases(held, &busy, &l));
        let parked = IdleFacts {
            park: true,
            hold: true,
            ..f(0, 0, 0)
        };
        assert!(idle_releases(held, &parked, &l));
        assert!(!idle_releases(CsState::CsOpening, &parked, &l));
    }

    // #263: under unbroken traffic the card goes back between two requests once the oldest job
    // has waited the max wait
    #[test]
    fn the_max_wait_yields_between_two_requests_whatever_the_pause() {
        let l = IdleLimits {
            yield_s: 60,
            pause_s: 10,
            fair_s: 600,
            release_s: 1800,
            max_wait_s: 1800,
        };
        let held = CsState::CsHeld;
        // nothing has been idle, and a request waits for its turn
        let f = |active, waited_s| IdleFacts {
            active,
            queued: 1,
            waiters: 1,
            waited_s,
            idle_s: 0,
            ..Default::default()
        };
        assert!(!max_wait_due(held, &f(0, 1799), &l));
        assert!(!idle_releases(held, &f(0, 1799), &l), "the waiting request is busy until then");
        assert!(max_wait_due(held, &f(1, 1800), &l));
        assert!(!idle_releases(held, &f(1, 1800), &l), "never while a request runs");
        assert!(idle_releases(held, &f(0, 1800), &l), "between two requests");
        // hold beats it, off is off, nobody waiting is nothing to yield to
        let hold = IdleFacts { hold: true, ..f(0, 1 << 20) };
        assert!(!max_wait_due(held, &hold, &l) && !idle_releases(held, &hold, &l));
        let off = IdleLimits { max_wait_s: 0, ..l };
        assert!(!max_wait_due(held, &f(0, 1 << 20), &off));
        assert!(!idle_releases(held, &f(0, 1 << 20), &off));
        let alone = IdleFacts { waiters: 0, ..f(0, 1 << 20) };
        assert!(!max_wait_due(held, &alone, &l));
        // only a holder yields
        assert!(!max_wait_due(CsState::CsOpening, &f(0, 1 << 20), &l));
    }

    #[test]
    fn release_only_is_the_old_idle_park_rule() {
        let l = IdleLimits::release_only(300);
        let held = CsState::CsHeld;
        let f = |idle_s| IdleFacts {
            idle_s,
            ..Default::default()
        };
        assert!(!idle_releases(held, &f(299), &l));
        assert!(idle_releases(held, &f(300), &l));
        let hold = IdleFacts {
            hold: true,
            ..f(10_000)
        };
        assert!(!idle_releases(held, &hold, &l));
    }
}
