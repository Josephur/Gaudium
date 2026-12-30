//! Who has the card, asked of Rust (`gaudium_base::core::card_share` and the decisions below it) and of Rattle
//! (`gaudium/rattle/rt/src/safety/card_queue.rt`): every state with every event and every flag, and the idle rules with
//! times at, below and past each limit.
#![cfg(feature = "rattle")]
use gaudium_base::both::Dice;
use gaudium_base::core::card_share::{idle_releases, max_wait_due, IdleFacts, IdleLimits};
use gaudium_base::decisions as v;
use gaudium_rattle::safety::card_queue as queue;

const STATES: [v::CsState; 6] =
    [v::CsState::CsOff, v::CsState::CsQueued, v::CsState::CsOpening, v::CsState::CsHeld, v::CsState::CsYielding, v::CsState::CsStuck];
const EVENTS: [v::CsEvent; 11] = [
    v::CsEvent::CsEvWant,
    v::CsEvent::CsEvGranted,
    v::CsEvent::CsEvRefused,
    v::CsEvent::CsEvCancel,
    v::CsEvent::CsEvLoaded,
    v::CsEvent::CsEvLoadFailed,
    v::CsEvent::CsEvYield,
    v::CsEvent::CsEvReleased,
    v::CsEvent::CsEvReleaseStuck,
    v::CsEvent::CsEvRecheck,
    v::CsEvent::CsEvReopen,
];
const BACKENDS: [v::BackendState; 6] = [
    v::BackendState::BeParked,
    v::BackendState::BeQueued,
    v::BackendState::BeLoading,
    v::BackendState::BeReady,
    v::BackendState::BeStopping,
    v::BackendState::BeFailed,
];

#[test]
fn every_step_and_what_it_asks_for_are_the_same() {
    for (s, state) in STATES.into_iter().enumerate() {
        let n = s as u8;
        assert_eq!(v::cs_holds_lock(state), queue::holds_lock(n));
        for (e, event) in EVENTS.into_iter().enumerate() {
            let (e, at) = (e as u8, format!("{state:?} {event:?}"));
            assert_eq!(STATES[usize::from(queue::step(n, e))], v::cs_step(state, event), "{at}");
            assert_eq!(v::cs_unlocks(state, event), queue::unlocks(n, e), "{at}");
            assert_eq!(v::cs_starts_open(state, event), queue::starts_open(n, e), "{at}");
            assert_eq!(v::cs_joins_queue(state, event), queue::ticket_moves(n, e, false), "{at}");
            assert_eq!(v::cs_leaves_queue(state, event), queue::ticket_moves(n, e, true), "{at}");
        }
        for flags in 0..32u8 {
            let [parked, stopping, lost, active, release] = [1, 2, 4, 8, 16].map(|bit| flags & bit != 0);
            assert_eq!(v::cs_may_load(state, parked, stopping, lost, active, release), queue::may_open(n, false, parked, stopping, lost, active, release));
            assert_eq!(v::cs_may_reopen(state, parked, stopping, lost, active, release), queue::may_open(n, true, parked, stopping, lost, active, release));
            let (free, failed) = (active, release);
            assert_eq!(v::cs_may_unlock(state, v::ikl_queue_unlock_ok(free, failed)), queue::may_unlock(n, free, failed));
        }
    }
    // what is no state and no event is refused in Rattle. Rust has no such value
    for state in 0..=255u8 {
        for event in 0..=255u8 {
            if state > 5 || event > 10 {
                assert_eq!(queue::step(state, event), 255);
                assert!(!queue::unlocks(state, event) && !queue::starts_open(state, event));
                assert!(!queue::ticket_moves(state, event, true) && !queue::ticket_moves(state, event, false));
            }
        }
        assert!(state <= 5 || !(queue::holds_lock(state) || queue::may_open(state, false, false, false, false, false, false) || queue::may_unlock(state, true, false)));
    }
}

#[test]
fn a_ticket_stands_for_a_waiter_once_it_is_closed_with_a_name_and_a_process() {
    for owner in [0, 1, 2, 255, 256, u64::from(u32::MAX) + 1, u64::MAX] {
        for (closed, has_pid) in [(false, false), (false, true), (true, false), (true, true)] {
            let known = closed && owner != 0 && has_pid;
            assert_eq!(v::cs_ticket_known(closed, owner, has_pid), known);
            assert_eq!(queue::ticket_known(closed, owner, has_pid), known);
        }
    }
}

#[test]
fn an_unused_grant_expires_at_the_grace_deadline() {
    for (since, grace, expected) in [(4, 5, false), (5, 5, true), (6, 5, true), (0, 0, true), (u64::MAX, u64::MAX, true)] {
        assert_eq!(v::cs_abandons_open(false, 0, since, grace, false, false, false), expected);
        assert_eq!(queue::abandons_open(false, 0, since, grace, false, false, false), expected);
    }
}

#[test]
fn a_park_cannot_skip_queued_work_on_hold_even_at_the_wait_limit() {
    let l = queue::Limits { yield_s: 0, pause_s: 0, fair_s: 0, release_s: 0, max_wait_s: 1 };
    let limits = IdleLimits { max_wait_s: 1, ..IdleLimits::release_only(0) };
    for (hold, queued, expected) in [(true, 1, false), (true, 0, true), (false, 1, true)] {
        let f = queue::Facts { active: 0, queued, hold, park: true, waiters: 1, idle_s: 0, waited_s: 1 };
        let facts = IdleFacts { queued, hold, park: true, waiters: 1, waited_s: 1, ..IdleFacts::default() };
        assert_eq!(idle_releases(v::CsState::CsHeld, &facts, &limits), expected);
        assert_eq!(queue::idle_releases(3, &f, &l), expected);
    }
}

/// A time at a limit, beside it, small, or any.
fn time(d: &mut Dice, limit: u64) -> u64 {
    match d.below(6) {
        0 => limit,
        1 => limit.wrapping_add(1),
        2 => limit.wrapping_sub(1),
        3 => 0,
        4 => d.below(50) as u64,
        _ => d.next() >> d.below(64),
    }
}

#[test]
fn the_idle_rules_and_the_rest_are_the_same() {
    let mut d = Dice(0xca4d);
    let mut seen = [[0usize; 2]; 5];
    for _ in 0..200_000 {
        let l = queue::Limits { yield_s: time(&mut d, 0), pause_s: time(&mut d, 0), fair_s: time(&mut d, 0), release_s: time(&mut d, 0), max_wait_s: time(&mut d, 0) };
        let (idle_limit, wait_limit) = ([l.yield_s, l.pause_s, l.release_s][d.below(3)], [l.fair_s, l.max_wait_s][d.below(2)]);
        let count = |d: &mut Dice| if d.below(2) == 0 { 0 } else { d.next() >> d.below(64) };
        let f = queue::Facts {
            active: count(&mut d),
            queued: count(&mut d),
            hold: d.below(3) == 0,
            park: d.below(4) == 0,
            waiters: count(&mut d),
            idle_s: time(&mut d, idle_limit),
            waited_s: time(&mut d, wait_limit),
        };
        let facts = IdleFacts { active: f.active, queued: f.queued, hold: f.hold, park: f.park, waiters: f.waiters, idle_s: f.idle_s, waited_s: f.waited_s };
        let limits = IdleLimits { yield_s: l.yield_s, pause_s: l.pause_s, fair_s: l.fair_s, release_s: l.release_s, max_wait_s: l.max_wait_s };
        let s = if d.below(3) == 0 { d.below(6) } else { 3 };
        let (due, back) = (max_wait_due(STATES[s], &facts, &limits), idle_releases(STATES[s], &facts, &limits));
        assert_eq!(due, queue::max_wait_due(s as u8, &f, &l), "{s} {f:?} {l:?}");
        assert_eq!(back, queue::idle_releases(s as u8, &f, &l), "{s} {f:?} {l:?}");

        let (since, grace) = (f.idle_s, idle_limit);
        let [loading, parked, stopping, lost] = [0; 4].map(|_| d.below(4) == 0);
        let gives_up = v::cs_abandons_open(loading, f.queued, since, grace, parked, stopping, lost);
        assert_eq!(gives_up, queue::abandons_open(loading, f.queued, since, grace, parked, stopping, lost));

        let b = d.below(6);
        let switch = v::router_can_switch(f.active, BACKENDS[b]);
        assert_eq!(switch, queue::may_switch(f.active, b as u8));
        let (busy, most) = (d.below(5) as u64, d.below(5) as u64);
        let admit = v::lane_can_admit(busy, most, loading, parked);
        assert_eq!(admit, queue::may_admit(busy, most, loading, parked));
        for (what, it) in [due, back, gives_up, switch, admit].into_iter().enumerate() {
            seen[what][usize::from(it)] += 1;
        }
    }
    println!("no and yes of each: {seen:?}");
    assert!(seen.iter().flatten().all(|&n| n > 5_000), "{seen:?}");
}
