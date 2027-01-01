//! The pool of decoder slots: how it starts, what it tells, what it lends and takes back, the same in Rust and in Rattle.
use super::{alike, near, num, or_none, Reached, EDGES};
use gaudium_both::both::Dice;
use gaudium_decisions::{self as v, VdecSlotPool};
use gaudium_rattle::safety::snapshot_slots as rt;

type Counts = (u64, u64);

fn counts(p: VdecSlotPool) -> Counts {
    let VdecSlotPool::VdecSlotPool(allocated, free) = p;
    (allocated, free)
}

fn fits(n: u128) -> Option<u64> {
    u64::try_from(n).ok()
}

/// What a pool tells, and what it is after `n` slots are taken and after `n` are given back. Both languages, each
/// held against sums and differences in 128 bits.
fn ask(allocated: u64, free: u64, n: u64) -> [Option<Counts>; 2] {
    let pool = VdecSlotPool::VdecSlotPool(allocated, free);
    let case = format!("{allocated} taken, {free} free, {n} asked");
    let [a, f, asked] = [allocated, free, n].map(u128::from);

    assert_eq!(alike(|| v::vdec_slot_allocated(pool), || rt::pool_allocated(allocated, free)), allocated, "{case}");
    assert_eq!(alike(|| v::vdec_slot_free(pool), || rt::pool_free(allocated, free)), free, "{case}");
    let total = alike(|| or_none(|| v::vdec_slot_total(pool)), || rt::pool_total(allocated, free));
    assert_eq!(total, fits(a + f), "{case}");

    let (left_free, left_taken) = (f.checked_sub(asked), a.checked_sub(asked));
    let lends = alike(|| v::vdec_slot_can_acquire(pool, n), || rt::pool_can_acquire(allocated, free, n));
    let takes = alike(|| v::vdec_slot_can_release(pool, n), || rt::pool_can_release(allocated, free, n));
    assert_eq!((lends, takes), (left_free.is_some(), left_taken.is_some()), "{case}");

    let after_take = alike(|| or_none(|| counts(v::vdec_slot_acquire(pool, n))), || rt::pool_acquire(allocated, free, n));
    let after_give = alike(|| or_none(|| counts(v::vdec_slot_release(pool, n))), || rt::pool_release(allocated, free, n));
    assert_eq!(after_take, left_free.map_or(Some((allocated, free)), |left| fits(a + asked).zip(fits(left))), "{case}");
    assert_eq!(after_give, left_taken.map_or(Some((allocated, free)), |left| fits(left).zip(fits(f + asked))), "{case}");
    // a pool whose slots can be counted always answers, and what it admits is what then moves
    if total.is_some() {
        let (after_take, after_give) = (after_take.expect("a pool"), after_give.expect("a pool"));
        assert_eq!((after_take != (allocated, free), after_give != (allocated, free)), (lends && n > 0, takes && n > 0), "{case}");
    }
    [after_take, after_give]
}

#[test]
fn both_start_every_pool_alike() {
    let mut d = Dice(1574);
    for cap in EDGES.into_iter().chain((0..10_000).map(|_| num(&mut d))) {
        let (allocated, free) = alike(|| Some(counts(v::vdec_slot_init(cap))), || rt::pool_init(cap)).expect("a pool");
        assert_eq!((allocated, free), (0, cap));
        // everything at once and back
        assert_eq!(ask(0, cap, cap)[0], Some((cap, 0)));
        assert_eq!(ask(cap, 0, cap)[1], Some((0, cap)));
        // one more than there is, and one of none
        ask(0, cap, cap.saturating_add(1));
        ask(cap, 0, cap.saturating_add(1));
        ask(0, cap, 1);
        ask(cap, 0, 1);
    }
}

#[test]
fn both_decide_alike_at_every_limit() {
    for allocated in EDGES {
        for free in EDGES {
            // beside what is free, what is taken, and what still fits beside each
            let at = [free, allocated, u64::MAX - allocated, u64::MAX - free];
            let around = at.into_iter().flat_map(|n| [n.wrapping_sub(1), n, n.wrapping_add(1)]);
            for n in EDGES.into_iter().chain(around) {
                ask(allocated, free, n);
            }
        }
    }
    // the most that a pool holds, and the first counts that are no pool
    assert_eq!(rt::pool_total(u64::MAX - 1, 1), Some(u64::MAX));
    assert_eq!(rt::pool_total(u64::MAX, 1), None);
    assert_eq!(ask(u64::MAX, 1, 1), [None, Some((u64::MAX - 1, 2))]);
    assert_eq!(ask(1, u64::MAX, 1), [Some((2, u64::MAX - 1)), None]);
    // which still lends and takes back what fits, and refuses the rest
    assert_eq!(ask(u64::MAX, u64::MAX, 0), [Some((u64::MAX, u64::MAX)); 2]);
    assert_eq!(ask(5, u64::MAX, 6), [Some((11, u64::MAX - 6)), Some((5, u64::MAX))]);
}

#[test]
fn both_decide_alike_for_any_counts() {
    let (mut d, mut reached) = (Dice(1217), Reached::default());
    for turn in 0..100_000 {
        let allocated = num(&mut d);
        let free = if turn % 2 == 0 { num(&mut d) } else { near(&mut d, u64::MAX - allocated) };
        let beside = [free, allocated, u64::MAX - allocated, u64::MAX - free][d.below(4)];
        let n = near(&mut d, beside);
        let [taken, given] = ask(allocated, free, n);
        let pool = allocated.checked_add(free).is_some();
        reached.note("a pool lends", pool && n > 0 && n <= free);
        reached.note("a pool refuses to lend", pool && n > free);
        reached.note("a pool takes back", pool && n > 0 && n <= allocated);
        reached.note("a pool refuses to take back", pool && n > allocated);
        reached.note("no pool, and it answers", !pool && taken.is_some() && given.is_some());
        reached.note("no pool, and lending ends", !pool && taken.is_none());
        reached.note("no pool, and taking back ends", !pool && given.is_none());
    }
    reached.each_at_least(1000);
}

/// A pool from its start through takers and givers as the decoder has them: it asks first, and changes the pool after a
/// yes. Each language keeps a pool of its own, beside a plain count of what is out.
#[test]
fn both_live_through_the_same_life() {
    let (mut d, mut reached) = (Dice(15_740), Reached::default());
    for turn in 0..2_000 {
        let cap = if turn % 4 == 0 { num(&mut d) } else { d.below(20) as u64 };
        let mut in_rust = v::vdec_slot_init(cap);
        let mut in_rattle = rt::pool_init(cap).expect("a pool");
        let mut out = 0u128;
        for _ in 0..60 {
            let (allocated, free) = in_rattle;
            let take = d.below(2) == 0;
            let there = if take { free } else { allocated };
            let n = if d.below(3) == 0 { near(&mut d, there) } else { d.below(6) as u64 };
            let yes = if take {
                alike(|| v::vdec_slot_can_acquire(in_rust, n), || rt::pool_can_acquire(allocated, free, n))
            } else {
                alike(|| v::vdec_slot_can_release(in_rust, n), || rt::pool_can_release(allocated, free, n))
            };
            assert_eq!(yes, u128::from(n) <= if take { u128::from(cap) - out } else { out });
            if yes {
                in_rust = if take { v::vdec_slot_acquire(in_rust, n) } else { v::vdec_slot_release(in_rust, n) };
                in_rattle = if take { rt::pool_acquire(allocated, free, n) } else { rt::pool_release(allocated, free, n) }.expect("a pool");
                out = if take { out + u128::from(n) } else { out - u128::from(n) };
            }
            assert_eq!(counts(in_rust), in_rattle);
            assert_eq!((u128::from(in_rattle.0), u128::from(in_rattle.1)), (out, u128::from(cap) - out));
            assert_eq!(alike(|| v::vdec_slot_total(in_rust), || rt::pool_total(in_rattle.0, in_rattle.1).expect("a pool")), cap);
            reached.note("lent", yes && take && n > 0);
            reached.note("not lent", !yes && take);
            reached.note("given back", yes && !take && n > 0);
            reached.note("not given back", !yes && !take);
            reached.note("full", yes && take && n > 0 && in_rattle.1 == 0);
            reached.note("empty again", yes && !take && n > 0 && in_rattle.0 == 0);
        }
    }
    reached.each_at_least(1000);
}
