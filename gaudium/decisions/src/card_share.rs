//! The server as a member of the card queue: when it waits for, opens, keeps and returns the card.
//!
//! Card sharing (`--card-queue`, docs/card-sharing.md): the decisions of the server as a member of
//! the card queue, the cooperative lock that several programs take before they open the one card.
//!
//! Decisions kept here:
//!   - the membership state machine (`cs_step`): the server opens the device only after the queue
//!     granted it the card, gives the lock back only after a release whose device check passed,
//!     leaves the queue when no request needs the card any more, and gives back a grant that came
//!     after it stopped waiting;
//!   - a model switch keeps the lock: the old engine is dropped, the device check passes, the new
//!     one is opened (`CsEvReopen`);
//!   - whether the server wants a ticket at all (`cs_wants_ticket`: a request waits, and the server
//!     is neither parked nor stopping), and when a grant nobody uses any more is given back
//!     (`cs_abandons_open`);
//!   - what each transition asks of the caller (`cs_may_open`, `cs_joins_queue`,
//!     `cs_leaves_queue`, `cs_unlocks`);
//!   - the idle rules (`cs_idle_action`): never release while a request runs or a model loads;
//!     release to a waiting job after the yield time (shorter once that job has waited the
//!     fairness time); without a waiter only after the long release time (0: never); always on an
//!     explicit park; never on an idle rule while `hold` is set.

/// Where the server stands with the queue and the device.
///   CsOff       no ticket, no lock, no device
///   CsQueued    a ticket in the queue; waiting for the grant
///   CsOpening   granted; the engine is loading (the device is opened here)
///   CsHeld      the engine is on the card
///   CsYielding  the engine is being dropped; the lock is kept until the device check passes
///   CsStuck     the engine was dropped but the device still shows a compute context: the lock is
///               kept, nothing is opened, the check is repeated
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CsState {
    CsOff,
    CsQueued,
    CsOpening,
    CsHeld,
    CsYielding,
    CsStuck,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CsEvent {
    CsEvWant,
    CsEvGranted,
    CsEvRefused,
    CsEvCancel,
    CsEvLoaded,
    CsEvLoadFailed,
    CsEvYield,
    CsEvReleased,
    CsEvReleaseStuck,
    CsEvRecheck,
    CsEvReopen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CsAction {
    CsKeep,
    CsRelease,
}

#[inline]
pub fn cs_step(s: CsState, ev: CsEvent) -> CsState {
    match (s, ev) {
        (CsState::CsOff, CsEvent::CsEvWant) => CsState::CsQueued,
        (CsState::CsOff, CsEvent::CsEvGranted) => CsState::CsYielding,
        (CsState::CsQueued, CsEvent::CsEvGranted) => CsState::CsOpening,
        (CsState::CsQueued, CsEvent::CsEvCancel) => CsState::CsOff,
        (CsState::CsQueued, CsEvent::CsEvRefused) => CsState::CsOff,
        (CsState::CsOpening, CsEvent::CsEvLoaded) => CsState::CsHeld,
        (CsState::CsOpening, CsEvent::CsEvLoadFailed) => CsState::CsYielding,
        (CsState::CsHeld, CsEvent::CsEvYield) => CsState::CsYielding,
        (CsState::CsHeld, CsEvent::CsEvReopen) => CsState::CsOpening,
        (CsState::CsYielding, CsEvent::CsEvReleased) => CsState::CsOff,
        (CsState::CsYielding, CsEvent::CsEvReleaseStuck) => CsState::CsStuck,
        (CsState::CsStuck, CsEvent::CsEvRecheck) => CsState::CsYielding,
        (st, _) => st,
    }
}

/// The device may be opened (the engine loaded) only in this state.
#[inline]
pub fn cs_may_open(s: CsState) -> bool {
    match s {
        CsState::CsOpening => true,
        _ => false,
    }
}

/// The server has a ticket in the queue (its waiter runs).
#[inline]
pub fn cs_has_ticket(s: CsState) -> bool {
    match s {
        CsState::CsQueued => true,
        _ => false,
    }
}

/// The server holds the queue's lock.
#[inline]
pub fn cs_holds_lock(s: CsState) -> bool {
    match s {
        CsState::CsOpening => true,
        CsState::CsHeld => true,
        CsState::CsYielding => true,
        CsState::CsStuck => true,
        _ => false,
    }
}

/// The server has the card's turn: the engine may load, or is loaded. Device work (a load, a model
/// switch) goes on only with the turn.
#[inline]
pub fn cs_has_turn(s: CsState) -> bool {
    match s {
        CsState::CsOpening => true,
        CsState::CsHeld => true,
        _ => false,
    }
}

#[inline]
pub fn cs_is_yielding(s: CsState) -> bool {
    match s {
        CsState::CsYielding => true,
        _ => false,
    }
}

#[inline]
pub fn cs_is_held(s: CsState) -> bool {
    match s {
        CsState::CsHeld => true,
        _ => false,
    }
}

#[inline]
pub fn cs_is_opening(s: CsState) -> bool {
    match s {
        CsState::CsOpening => true,
        _ => false,
    }
}

#[inline]
pub fn cs_ev_is_grant(ev: CsEvent) -> bool {
    match ev {
        CsEvent::CsEvGranted => true,
        _ => false,
    }
}

#[inline]
pub fn cs_ev_is_reopen(ev: CsEvent) -> bool {
    match ev {
        CsEvent::CsEvReopen => true,
        _ => false,
    }
}

#[inline]
pub fn cs_ev_is_released(ev: CsEvent) -> bool {
    match ev {
        CsEvent::CsEvReleased => true,
        _ => false,
    }
}

#[inline]
pub fn cs_is_stuck(s: CsState) -> bool {
    match s {
        CsState::CsStuck => true,
        _ => false,
    }
}

#[inline]
pub fn cs_ev_is_want(ev: CsEvent) -> bool {
    match ev {
        CsEvent::CsEvWant => true,
        _ => false,
    }
}

#[inline]
pub fn cs_ev_is_loaded(ev: CsEvent) -> bool {
    match ev {
        CsEvent::CsEvLoaded => true,
        _ => false,
    }
}

#[inline]
pub fn cs_ev_is_recheck(ev: CsEvent) -> bool {
    match ev {
        CsEvent::CsEvRecheck => true,
        _ => false,
    }
}

#[inline]
pub fn cs_ev_is_release_stuck(ev: CsEvent) -> bool {
    match ev {
        CsEvent::CsEvReleaseStuck => true,
        _ => false,
    }
}

#[inline]
pub fn cs_ev_ends_ticket(ev: CsEvent) -> bool {
    match ev {
        CsEvent::CsEvGranted => true,
        CsEvent::CsEvCancel => true,
        CsEvent::CsEvRefused => true,
        _ => false,
    }
}

#[inline]
pub fn cs_ev_ends_use(ev: CsEvent) -> bool {
    match ev {
        CsEvent::CsEvLoadFailed => true,
        CsEvent::CsEvYield => true,
        _ => false,
    }
}

#[inline]
pub fn cs_ev_ends_load(ev: CsEvent) -> bool {
    match ev {
        CsEvent::CsEvLoaded => true,
        CsEvent::CsEvLoadFailed => true,
        _ => false,
    }
}

#[inline]
pub fn cs_ev_ends_held(ev: CsEvent) -> bool {
    match ev {
        CsEvent::CsEvYield => true,
        CsEvent::CsEvReopen => true,
        _ => false,
    }
}

/// This transition starts the server's waiter (a ticket appears).
#[inline]
pub fn cs_joins_queue(s: CsState, ev: CsEvent) -> bool {
    (((!(cs_has_ticket(s)))) && (cs_has_ticket(cs_step(s, ev))))
}

/// This transition stops the server's waiter (its ticket goes).
#[inline]
pub fn cs_leaves_queue(s: CsState, ev: CsEvent) -> bool {
    ((cs_has_ticket(s)) && ((!(cs_has_ticket(cs_step(s, ev))))))
}

/// This transition gives the queue's lock back.
#[inline]
pub fn cs_unlocks(s: CsState, ev: CsEvent) -> bool {
    ((cs_holds_lock(s)) && ((!(cs_holds_lock(cs_step(s, ev))))))
}

/// This transition is the one where the device gets opened.
#[inline]
pub fn cs_starts_open(s: CsState, ev: CsEvent) -> bool {
    (((!(cs_may_open(s)))) && (cs_may_open(cs_step(s, ev))))
}

/// The server wants a ticket in the queue: a request waits for the card, and the server is not
/// parked, not stopping, not in the pause after a refusal (`blocked`: the requests that met the
/// refusal have not all failed yet) and its last waiter is not still ending (`leaving`). A server
/// that queues and no longer wants a ticket leaves.
#[inline]
pub fn cs_wants_ticket(wanted: u64, blocked: bool, leaving: bool, parked: bool, stopping: bool) -> bool {
    ((((wanted) > (0_u64))) && ((!(((((blocked) || (leaving))) || (((parked) || (stopping))))))))
}

/// The server is closing: parked, stopping, or its lock was lost. It loads nothing any more.
#[inline]
pub fn cs_closing(parked: bool, stopping: bool, lost: bool) -> bool {
    ((parked) || (((stopping) || (lost))))
}

/// A grant is given back: no load runs, and the server is closing, or no request waits and `grace_s`
/// passed since the grant.
#[inline]
pub fn cs_abandons_open(loading: bool, wanted: u64, since_s: u64, grace_s: u64, parked: bool, stopping: bool, lost: bool) -> bool {
    (((!(loading))) && (((cs_closing(parked, stopping, lost)) || ((((!(((wanted) > (0_u64))))) && (((grace_s) <= (since_s))))))))
}

/// The device is free: no compute context on it and none being released.
#[inline]
pub fn cs_device_free(active: bool, in_release: bool) -> bool {
    (!(((active) || (in_release))))
}

/// The load may open the device: the server's turn to open, the server not closing, the device free.
#[inline]
pub fn cs_may_load(s: CsState, parked: bool, stopping: bool, lost: bool, active: bool, in_release: bool) -> bool {
    ((cs_may_open(s)) && ((((!(cs_closing(parked, stopping, lost)))) && (cs_device_free(active, in_release)))))
}

/// A held server whose old engine is gone may load another model without queueing again: the server
/// not closing, the device free.
#[inline]
pub fn cs_may_reopen(s: CsState, parked: bool, stopping: bool, lost: bool, active: bool, in_release: bool) -> bool {
    ((cs_is_held(s)) && ((((!(cs_closing(parked, stopping, lost)))) && (cs_device_free(active, in_release)))))
}

/// The waiter ended with the grant: its exit says so, or the queue lists this server as the holder
/// (a waiter stopped between the grant and its exit).
#[inline]
pub fn cs_granted(exit_ok: bool, listed: bool) -> bool {
    ((exit_ok) || (listed))
}

/// The queue's lock may be given back now: the release is this state's next step, and the device is
/// free (`free` false also when the device cannot be asked).
#[inline]
pub fn cs_may_unlock(s: CsState, free: bool) -> bool {
    ((cs_unlocks(s, CsEvent::CsEvReleased)) && (free))
}

/// A release is complete: the queue no longer lists this server as the holder (it took the lock back,
/// or the lock was broken from outside: then what is on the device is not this server's).
#[inline]
pub fn cs_release_done(free: bool, listed: bool) -> bool {
    (!(listed))
}

/// The lock is lost: a renewal failed and the queue does not list this server as the holder.
#[inline]
pub fn cs_lock_lost(renewed: bool, listed: bool) -> bool {
    (((!(renewed))) && ((!(listed))))
}

#[inline]
pub fn cs_is_release(a: CsAction) -> bool {
    match a {
        CsAction::CsRelease => true,
        CsAction::CsKeep => false,
    }
}

#[inline]
pub fn cs_bool_action(r: bool) -> CsAction {
    match r {
        true => CsAction::CsRelease,
        false => CsAction::CsKeep,
    }
}

/// Release with nobody waiting: after `release_s` idle seconds; 0 keeps the card.
#[inline]
pub fn cs_release_due(idle_s: u64, release_s: u64) -> bool {
    ((((release_s) > (0_u64))) && (((release_s) <= (idle_s))))
}

/// The oldest waiting job has waited the fairness time (`fair_s`; 0: off).
#[inline]
pub fn cs_fair_due(waited_s: u64, fair_s: u64) -> bool {
    ((((fair_s) > (0_u64))) && (((fair_s) <= (waited_s))))
}

#[inline]
pub fn cs_yield_after_on(fair: bool, yield_s: u64, pause_s: u64) -> u64 {
    match fair {
        true => (yield_s).min(pause_s),
        false => yield_s,
    }
}

/// Idle seconds after which the server yields to a waiting job: `yield_s`, or the shorter pause
/// `pause_s` once the oldest waiter has waited `fair_s`.
#[inline]
pub fn cs_yield_after(yield_s: u64, pause_s: u64, waited_s: u64, fair_s: u64) -> u64 {
    cs_yield_after_on(cs_fair_due(waited_s, fair_s), yield_s, pause_s)
}

#[inline]
pub fn cs_free_action(park: bool, hold: bool, waited: bool, yield_due: bool, release_due: bool) -> CsAction {
    match park {
        true => CsAction::CsRelease,
        false => match hold {
        true => CsAction::CsKeep,
        false => cs_bool_action(((((waited) && (yield_due))) || (release_due))),
    },
    }
}

#[inline]
pub fn cs_held_action(busy: bool, hold: bool, park: bool, waited: bool, yield_due: bool, release_due: bool) -> CsAction {
    match busy {
        true => CsAction::CsKeep,
        false => cs_free_action(park, hold, waited, yield_due, release_due),
    }
}

/// What the idle watchdog does now. `active`: requests running; `hold`: the hold switch;
/// `park`: a park is asked for, or the lock was lost; `waiters`: other tickets in the queue; `idle_s`:
/// seconds since the last request ended; `waited_s`: how long the oldest waiter has waited;
/// `yield_s`, `pause_s`, `fair_s`, `release_s`: the limits (`--idle-yield`,
/// `--card-fair-pause`, `--card-fair-wait`, `--idle-release`).
#[inline]
pub fn cs_idle_action(st: CsState, active: u64, hold: bool, park: bool, waiters: u64, idle_s: u64, waited_s: u64, yield_s: u64, pause_s: u64, fair_s: u64, release_s: u64) -> CsAction {
    match st {
        CsState::CsHeld => cs_held_action(((active) > (0_u64)), hold, park, ((waiters) > (0_u64)), ((cs_yield_after(yield_s, pause_s, waited_s, fair_s)) <= (idle_s)), cs_release_due(idle_s, release_s)),
        CsState::CsOff => CsAction::CsKeep,
        CsState::CsQueued => CsAction::CsKeep,
        CsState::CsOpening => CsAction::CsKeep,
        CsState::CsYielding => CsAction::CsKeep,
        CsState::CsStuck => CsAction::CsKeep,
    }
}

/// The long release time is either off (0) or not yet reached.
#[inline]
pub fn cs_not_yet(off: bool, i: u64, d: u64) -> u64 {
    if off { 0_u64 } else { (i).checked_add((1_u64).checked_add(d).expect("a number past 64 bits")).expect("a number past 64 bits") }
}
