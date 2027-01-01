//! Every safety decision that exists in Rattle (`gaudium/rattle/rt/src/safety/`) against the Rust it stands for: the
//! functions of `gaudium_base::decisions` and of `prefix_park::plan`. Numbers at the limits of
//! 64 bits and around each other, and whole runs of each state machine, compared step by step in every mode of
//! `GAUDIUM_RATTLE`. Where Rust ends the process over a number that does not fit, Rattle says that there is none.
#![cfg(feature = "rattle")]
use gaudium_base::both::{self, Dice, Part, Same};
use gaudium_base::prefix_park::plan::{self, SlotAsk};
use gaudium_base::decisions as v;
use gaudium_rattle::safety::{circuit_breaker as cb, prefix_park as park, snapshot_mem as mem, snapshot_slots as slots};
use std::panic::{catch_unwind, resume_unwind, UnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// The answers that the cases must reach, each many times: a test of refusals alone would show little.
const REACHED: [&str; 10] = [
    "a size admitted", "a plan of slots", "a plan cut to what fits", "a piece inside its slot", "a slot to save into", "decoder slots taken",
    "a loop found", "a request ended", "a request nudged", "a number past 64 bits",
];
static SEEN: [AtomicUsize; 10] = [const { AtomicUsize::new(0) }; 10];

fn reached(what: usize, it: bool) {
    SEEN[what].fetch_add(usize::from(it), Relaxed);
}

const EDGES: [u64; 24] = [
    0, 1, 2, 3, 7, 8, 127, 128, 255, 256, 4095, 4096, (1 << 20) - 1, 1 << 20, 1 << 30, (1 << 32) - 1, 1 << 32, 1 << 36, 96 << 30, 1 << 62,
    u64::MAX / 3, u64::MAX / 2, u64::MAX - 1, u64::MAX,
];

/// A number at a limit, a small one, or any.
fn num(d: &mut Dice) -> u64 {
    match d.below(3) {
        0 => EDGES[d.below(EDGES.len())],
        1 => d.below(64) as u64,
        _ => d.next() >> d.below(64),
    }
}

/// A number at `x`, beside it, or any.
fn near(d: &mut Dice, x: u64) -> u64 {
    match d.below(4) {
        0 => x,
        1 => x.wrapping_add(1),
        2 => x.wrapping_sub(1),
        _ => num(d),
    }
}

/// What Rust answers, or none where it ends the process over a number that does not fit 64 bits. That panic alone
/// counts as none and is not written. Any other goes on and fails the test.
fn or_none<T>(f: impl FnOnce() -> T + UnwindSafe) -> Option<T> {
    fn no_number(why: &(dyn std::any::Any + Send)) -> bool {
        let text = why.downcast_ref::<String>().map(String::as_str).or_else(|| why.downcast_ref::<&str>().copied());
        text == Some("a number past 64 bits")
    }
    static QUIET: std::sync::Once = std::sync::Once::new();
    QUIET.call_once(|| {
        let written = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !no_number(info.payload()) {
                written(info)
            }
        }));
    });
    let answer = match catch_unwind(f) {
        Ok(answer) => Some(answer),
        Err(why) if no_number(&*why) => None,
        Err(why) => resume_unwind(why),
    };
    reached(9, answer.is_none());
    answer
}

/// Both answers to one question: a difference fails the test in `both::compare`.
fn alike<T: PartialEq>(rust: impl Fn() -> T, rattle: impl Fn() -> T) {
    let (_, same) = both::compare(Part::SafetyCore, 8, || Same(rust()), || Same(rattle()));
    assert!(same);
}

#[test]
fn refusal_depends_on_the_rounded_address_and_both_row_products() {
    let last = u64::MAX - 3;
    for x in [last - 1, last, last + 1] {
        assert_eq!(mem::align_up(x, 4), or_none(|| v::align_up(x, 4)));
    }
    // No cache format has zero-byte elements, but the numeric border accepts that input.
    assert_eq!(mem::kv_row_bytes(1, 1, 0), Some(0));
    assert_eq!(mem::kv_row_bytes(u64::MAX, 2, 0), None);
    assert_eq!(mem::kv_row_bytes(u64::MAX, 1, 2), None);
}

#[test]
fn overflow_is_distinct_from_a_plan_that_does_not_fit() {
    let max = u64::MAX;
    for (n, bytes, planned, usable, expected) in [
        (1, 1, max, max, None),
        (max, 2, 0, max, None),
        (1, 1, max - 1, max - 1, Some(0)),
        (1, 1, max - 1, max, Some(1)),
    ] {
        assert_eq!(or_none(|| v::pc_grant_checked_in_rust(n, bytes, planned, usable)), expected);
        assert_eq!(slots::grant_checked(n, bytes, planned, usable), expected);
        let fits = expected.map(|grant| grant == n);
        assert_eq!(or_none(|| v::ln_plan_fits_in_rust(n, bytes, planned, usable)), fits);
        assert_eq!(mem::plan_fits(n, bytes, planned, usable), fits);
    }
    assert_eq!(v::kv_piece_len(2, 1, 8), 0);
    assert_eq!(mem::piece_len(2, 1, 8), 0);
    assert_eq!(v::cb_ring_slot(7, 0), 7);
    assert_eq!(cb::ring_slot(7, 0), 7);
}

/// The memory of a plan: what is usable, what fits, and how much of it.
fn memory(d: &mut Dice) {
    let (a, b) = (num(d), num(d));
    let (c, e, f) = (near(d, a), near(d, b), num(d));
    alike(|| or_none(|| v::hbm_usable_in_rust(a, c, e)), || mem::usable(a, c, e));
    alike(|| v::hbm_check_fit_in_rust(a, c), || match mem::fit(a, c) {
        Ok(margin) => v::HbmFit::HbmFits(margin),
        Err(short) => v::HbmFit::HbmShort(short),
    });
    alike(|| or_none(|| v::ln_plan_bytes(a, b, f)), || mem::plan_bytes(a, b, f));
    let room = near(d, a.wrapping_mul(b).wrapping_add(f));
    alike(|| or_none(|| v::ln_plan_fits_in_rust(a, b, f, room)), || mem::plan_fits(a, b, f, room));
    alike(|| v::ln_lanes_fit_in_rust(b, f, room), || mem::lanes_fit(b, f, room));
    alike(|| v::hc_budget_fits_in_rust(a, e, c), || mem::host_budget_fits(a, e, c));
    alike(|| or_none(|| v::hbm_ledger_total(v::HbmLedger::HbmLedger(a, b, c, e, f))), || mem::ledger_total(a, b, c, e, f));
    alike(|| or_none(|| v::align_up(a, b)), || mem::align_up(a, b));
    for dtype in [v::KvDtype::KvBf16, v::KvDtype::KvFp8, v::KvDtype::KvK8v4] {
        alike(|| or_none(|| v::kv_row_bytes(a, b, dtype)), || mem::kv_row_bytes(a, b, v::kv_elem_bytes(dtype)));
    }
    alike(|| v::kv_range_inside(a, e, c), || mem::range_inside(a, e, c));
    alike(|| v::kv_piece_len(a, c, b), || mem::piece_len(a, c, b));
    // slots behind a plan
    alike(|| v::hbm_grant_prefix_slots_in_rust(a, b, f, room), || slots::grant(a, b, f, room));
    alike(|| or_none(|| v::pc_grant_checked_in_rust(a, b, f, room)), || slots::grant_checked(a, b, f, room));
}

/// What parking admits and plans, where a piece lies, and which slot the next prompt takes.
fn parking(d: &mut Dice) {
    // sizes as text gives them, and any bits of a float
    let gb = match d.below(4) {
        0 => f64::from_bits(d.next()),
        1 => [0.0, -0.0, 64.0, 64.000_000_000_000_01, 63.999_999_999_999_99, f64::MIN_POSITIVE, 5e-324, f64::NAN, f64::INFINITY, 1e-9, 1.0][d.below(11)],
        2 => f64::from_bits(64f64.to_bits().wrapping_add(d.below(5) as u64).wrapping_sub(2)),
        _ => d.below(70_000) as f64 / 1000.0,
    };
    alike(|| plan::admit_gib_in_rust(gb), || park::admit_gib(gb));
    reached(0, park::admit_gib(gb).is_some());
    let rows = near(d, 1 << 20);
    alike(|| plan::admit_rows_in_rust(rows), || park::admit_rows(rows));

    let small = |d: &mut Dice| if d.below(8) == 0 { num(d) } else { d.below(40) as u64 };
    // any numbers, or the plan of an engine: `step` is about a slot of it
    let (mut ask, step) = if d.below(3) == 0 {
        let ask = SlotAsk { most: num(d), rows: small(d).wrapping_mul(64), tile: small(d), runs: small(d), piece: num(d) >> d.below(40), state: num(d) >> 20, ring: num(d) >> 20, planned: num(d), usable: None };
        (ask, ask.most >> d.below(8))
    } else {
        let tile = 1 + d.below(256) as u64;
        let (runs, piece, rows) = (1 + d.below(64) as u64, tile * (1 + d.below(4096) as u64), tile * d.below(40) as u64 + d.below(tile as usize) as u64);
        let (state, ring) = (d.below(1 << 20) as u64, d.below(1 << 20) as u64);
        let slot = runs * (rows / tile) * piece + state + ring;
        let most = slot * d.below(12) as u64 + [0, 0, 1, slot / 2, slot - 1][d.below(5)];
        (SlotAsk { most, rows, tile, runs, piece, state, ring, planned: d.next() >> 27, usable: None }, slot)
    };
    if d.below(3) != 0 {
        let room = step.wrapping_mul(d.below(14) as u64);
        ask.usable = Some(near(d, ask.planned.wrapping_add(room)));
    }
    alike(|| plan::slot_plan_in_rust(&ask), || plan::slot_plan_in_rattle(&ask));
    let planned = plan::slot_plan_in_rattle(&ask).ok();
    reached(1, planned.is_some());
    reached(2, planned.is_some_and(|p| p.slots < p.wanted));

    let (slot, run, t, n, runs, cap, piece, slot_bytes) = (small(d), small(d), small(d), small(d), small(d), small(d), num(d) >> d.below(50), num(d));
    let in_rust = || {
        if slot >= n || !v::pk_piece_ok(run, t, runs, cap) {
            return None;
        }
        or_none(|| {
            let within = v::pk_piece_off(run, t, cap, piece);
            let begin = v::pk_slot_off(slot, slot_bytes);
            (within.checked_add(piece)? <= slot_bytes).then_some(())?;
            begin.checked_add(within)
        })
        .flatten()
    };
    alike(in_rust, || park::piece_at(slot, run, t, n, runs, cap, piece, slot_bytes));
    reached(3, in_rust().is_some());

    // a table of slots: few values, so that slots tie
    let n = d.below(12);
    let first: Vec<u64> = (0..n).map(|_| d.below(3) as u64 * 4).collect();
    let free: Vec<bool> = (0..n).map(|_| d.below(3) == 0).collect();
    let used: Vec<u64> = (0..n).map(|_| d.below(5) as u64).collect();
    let keep = (d.below(2) == 0).then(|| d.below(n + 1));
    let in_rust = || {
        // as `ParkTier::save` picks it
        let mut best: Option<(usize, u64, bool, u64)> = None;
        for i in 0..n {
            if !v::pk_slot_may_take(keep == Some(i)) {
                continue;
            }
            let better = match best {
                None => true,
                Some((_, bf, bfree, bused)) => v::pk_slot_better(first[i], free[i], used[i], bf, bfree, bused),
            };
            if better {
                best = Some((i, first[i], free[i], used[i]));
            }
        }
        best.map(|b| b.0)
    };
    let bytes: Vec<u8> = free.iter().map(|&f| u8::from(f)).collect();
    alike(in_rust, || park::victim(&first, &bytes, &used, keep));
    reached(4, in_rust().is_some());
    let (x, y) = (num(d), num(d));
    let (bx, by, fx, fy) = (near(d, x), near(d, y), d.below(2) == 0, d.below(2) == 0);
    alike(|| v::pk_slot_better(x, fx, y, bx, fy, by), || park::slot_better(x, fx, y, bx, fy, by));
}

const LIVES: [v::PkLife; 4] = [v::PkLife::PkFree, v::PkLife::PkWriting, v::PkLife::PkReady, v::PkLife::PkReading];
const PARK_EVENTS: [v::PkEv; 7] =
    [v::PkEv::PkBeginWrite, v::PkEv::PkWriteOk, v::PkEv::PkWriteFail, v::PkEv::PkBeginRead, v::PkEv::PkReadOk, v::PkEv::PkReadFail, v::PkEv::PkDrop];

/// The life of a parking slot, through a run of events.
fn park_life(d: &mut Dice) {
    let (mut life, mut number) = (v::PkLife::PkFree, 0u8);
    for _ in 0..1 + d.below(40) {
        let ev = d.below(7);
        life = v::pk_step(life, PARK_EVENTS[ev]);
        number = park::life_step(number, ev as u8);
        alike(|| LIVES.iter().position(|&l| l == life).map(|at| at as u8), || Some(number));
    }
    // what is no life and no event is none in Rattle. Rust has no such value
    let (no_life, no_event, any) = (4 + d.below(252) as u8, 7 + d.below(249) as u8, d.next() as u8);
    assert_eq!((park::life_step(no_life, any), park::life_step(number, no_event)), (255, 255));
}

fn slot_numbers(s: v::SlotState) -> slots::Slot {
    let (state, epoch) = match s {
        v::SlotState::SlotFree => (0, 0),
        v::SlotState::SlotFilling => (1, 0),
        v::SlotState::SlotLoaded => (2, 0),
        v::SlotState::SlotReady => (3, 0),
        v::SlotState::SlotRetiringUnbound => (4, 0),
        v::SlotState::SlotRetiringEpoch(epoch) => (5, epoch),
    };
    slots::Slot { state, epoch }
}

/// A slot of expert weights through a run of what happens to it, and a pool of decoder slots through a run of
/// taking and giving back.
fn slot_lives(d: &mut Dice) {
    use slots::SlotOp::*;
    let (mut s, mut number) = (v::SlotState::SlotFree, slots::Slot { state: 0, epoch: 0 });
    for _ in 0..1 + d.below(40) {
        let arg = if d.below(2) == 0 { d.below(6) as u64 } else { num(d) };
        let op = [BeginFill, MarkLoaded, Publish, BeginRetire, RollbackRetire, SetRetireEpoch, Quiesce, Take][d.below(8)];
        s = match op {
            BeginFill => v::slot_begin_fill(s),
            MarkLoaded => v::slot_mark_loaded(s),
            Publish => v::slot_publish(s),
            BeginRetire => v::slot_begin_retire(s),
            RollbackRetire => v::slot_rollback_retire(s),
            SetRetireEpoch => v::slot_set_retire_epoch(s, arg),
            Quiesce => v::slot_quiesce(s, arg),
            Take => v::slot_take(s, arg & 1 != 0, arg & 2 != 0),
        };
        number = slots::slot_step(number, op, arg);
        alike(|| slot_numbers(s), || number);
        assert_eq!(slots::slot_step(slots::Slot { state: 6 + (arg % 250) as u8, epoch: arg }, op, arg).state, 255);
        alike(|| (v::slot_is_readable(s), v::slot_is_writable(s)), || (slots::slot_readable(number.state), slots::slot_writable(number.state)));
    }

    let (mut allocated, mut free) = (num(d) >> 1, num(d));
    for _ in 0..1 + d.below(30) {
        let (take, n) = (d.below(2) == 0, if d.below(3) == 0 { num(d) } else { d.below(9) as u64 });
        let pool = v::VdecSlotPool::VdecSlotPool(allocated, free);
        let in_rust = or_none(|| match if take { v::vdec_slot_acquire(pool, n) } else { v::vdec_slot_release(pool, n) } {
            v::VdecSlotPool::VdecSlotPool(a, f) => (a, f),
        });
        alike(|| in_rust, || if take { slots::pool_acquire(allocated, free, n) } else { slots::pool_release(allocated, free, n) });
        let Some((a, f)) = in_rust else { break };
        reached(5, take && a > allocated);
        // no slot is made or lost
        assert_eq!(u128::from(a) + u128::from(f), u128::from(allocated) + u128::from(free));
        (allocated, free) = (a, f);
    }
}

const CB_EVENTS: [v::CbEvent; 4] = [v::CbEvent::CbEvHealthy, v::CbEvent::CbEvNanInf, v::CbEvent::CbEvRepLoop, v::CbEvent::CbEvHang];

fn guard_numbers(g: v::CbGuardState) -> cb::Guard {
    let (kind, value) = match g {
        v::CbGuardState::CbWatching(n) => (0, n),
        v::CbGuardState::CbNudgeActive(n) => (1, n),
        v::CbGuardState::CbAborted(v::CbTripReason::CbReasonNanInf) => (2, 1),
        v::CbGuardState::CbAborted(v::CbTripReason::CbReasonRepLoop) => (2, 2),
        v::CbGuardState::CbAborted(v::CbTripReason::CbReasonHang) => (2, 3),
    };
    cb::Guard { kind, value }
}

/// The guard of a request through a run of events, and the loop detector through a run of tokens.
fn breaker(d: &mut Dice) {
    let max = if d.below(4) == 0 { num(d) } else { d.below(5) as u64 };
    let (mut guard, mut number) = (v::CbGuardState::CbWatching(0), cb::Guard { kind: 0, value: 0 });
    if d.below(8) == 0 {
        // a guard that no request reaches: its nudges at the limit of the numbers
        let n = near(d, u64::MAX);
        (guard, number) = (v::CbGuardState::CbNudgeActive(n), cb::Guard { kind: 1, value: n });
    }
    let bounded = number.value <= max;
    for _ in 0..1 + d.below(40) {
        // mostly tokens that are fine and loops: an end is the end of what a run shows
        let kinds = if d.below(6) == 0 { 9 } else { 7 };
        let ev = [0, 0, 0, 2, 2, 2, 2, 1, 3][d.below(kinds)];
        let was = number;
        guard = v::cb_guard_step(guard, CB_EVENTS[ev], max);
        number = cb::guard_step(number, ev as u8, max);
        alike(|| guard_numbers(guard), || number);
        reached(7, was.kind != 2 && number.kind == 2);
        reached(8, number.kind == 1 && number.value > was.value);
        // an ended request stays ended, and no request gets more nudges than it may
        assert!(was.kind != 2 || number == was);
        assert!(!bounded || number.kind == 2 || number.value <= max);
    }
    // what is no guard and no event is none in Rattle. Rust has no such value
    let (no_kind, no_event) = (3 + d.below(253) as u8, 4 + d.below(252) as u8);
    assert_eq!((cb::guard_step(cb::Guard { kind: no_kind, value: 0 }, 0, max).kind, cb::guard_step(cb::Guard { kind: 0, value: 0 }, no_event, max).kind), (3, 3));

    let (cycles, span) = (if d.below(6) == 0 { num(d) } else { d.below(5) as u64 }, if d.below(6) == 0 { num(d) } else { d.below(12) as u64 });
    let (mut state, mut number) = (v::CbLoopState::CbLoopArmed(0, 0), cb::Loop { state: 0, period: 0, streak: 0 });
    if d.below(8) == 0 {
        let streak = near(d, u64::MAX);
        (state, number) = (v::CbLoopState::CbLoopArmed(3, streak), cb::Loop { state: 0, period: 3, streak });
    }
    for _ in 0..1 + d.below(40) {
        let period = if d.below(5) == 0 { num(d) } else { 3 };
        let need = or_none(|| v::cb_loop_need(period, cycles, span));
        alike(|| need, || cb::loop_need(period, cycles, span));
        let need = need.unwrap_or_else(|| num(d));
        let next = or_none(|| v::cb_loop_step(state, period, need));
        let numbers = |s: v::CbLoopState| match s {
            v::CbLoopState::CbLoopArmed(period, streak) => cb::Loop { state: 0, period, streak },
            v::CbLoopState::CbLoopTripped(period, streak) => cb::Loop { state: 1, period, streak },
        };
        alike(|| next.map(numbers), || cb::loop_step(number, period, need));
        let Some(next) = next else { break };
        reached(6, number.state == 0 && numbers(next).state == 1);
        (state, number) = (next, numbers(next));
    }

    let (seq, cap) = (num(d), num(d));
    alike(|| v::cb_ring_slot(seq, cap), || cb::ring_slot(seq, cap));
}

/// The cases of each kind. Every case of the last four is a whole run of a state machine.
const CASES: usize = 20_000;

#[test]
fn every_safety_decision_is_the_same_in_rust_and_in_rattle() {
    let mut d = Dice(0x5afe);
    let kinds: [(&str, fn(&mut Dice)); 5] =
        [("memory and slots of a plan", memory), ("parking", parking), ("life of a parking slot", park_life), ("expert slots and decoder pool", slot_lives), ("circuit breaker", breaker)];
    for (name, kind) in kinds {
        (0..CASES).for_each(|_| kind(&mut d));
        println!("{name}: {CASES} cases");
    }
    // every 16 bits of a logit
    for bits in 0..=u16::MAX {
        let in_rust: u8 = match v::cb_classify_bf16(u64::from(bits)) {
            v::CbLogitKind::CbFinite => 0,
            v::CbLogitKind::CbInf => 1,
            v::CbLogitKind::CbNan => 2,
        };
        alike(|| (in_rust, v::cb_logit_ok(u64::from(bits))), || (cb::kind_of(u64::from(bits)), cb::kind_of(u64::from(bits)) == 0));
    }
    alike(plan::life_table_in_rust, park::life_table);
    for (what, seen) in REACHED.iter().zip(&SEEN) {
        let seen = seen.load(Relaxed);
        println!("{what}: {seen} times");
        assert!(seen >= 1000, "{what}: only {seen} times");
    }
    let report = both::report();
    let line = report.lines().find(|l| l.contains("SafetyCore")).expect("a line for the part");
    println!("{line}");
    assert!(line.contains(" 0 differ"), "{line}");
}
