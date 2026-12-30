//! `heap_meter`: the slots of its table for every place in small tables, and any numbers.
use super::{alike, near, num, or_none, Reached};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_rattle::safety::heap_table as table;

#[test]
fn every_place_of_a_small_table_is_the_same() {
    for cap in 0..14u64 {
        for home in 0..=cap {
            alike(|| v::meter_slot(home, cap), || table::first_slot(home, cap));
            alike(|| Some(v::meter_next(home, cap)), || table::next_slot(home, cap));
            for hole in 0..=cap {
                for at in 0..=cap {
                    let moves = alike(|| Some(v::meter_shifts(home, hole, at, cap)), || table::moves_back(home, hole, at, cap));
                    if home < cap && hole < cap && at < cap {
                        // as a search goes: from `home` slot by slot up to `at`
                        let mut slot = home;
                        while slot != hole && slot != at {
                            slot = v::meter_next(slot, cap);
                        }
                        assert_eq!(moves, Some(slot == hole), "{home} {hole} {at} of {cap}");
                    }
                }
            }
        }
    }
}

#[test]
fn any_table_and_any_charge_are_the_same() {
    let (mut d, mut seen) = (Dice(0x7ab1e), Reached::default());
    for _ in 0..80_000 {
        let (a, b, c) = (num(&mut d), num(&mut d), num(&mut d));
        alike(|| v::meter_slot(a, b), || table::first_slot(a, b));
        let at = near(&mut d, b);
        alike(|| or_none(|| v::meter_next(at, b)), || table::next_slot(at, b));
        alike(|| or_none(|| v::meter_shifts(a, c, at, b)), || table::moves_back(a, c, at, b));
        alike(|| v::meter_need(a), || table::need(a));
        let cap = near(&mut d, a.wrapping_add(a / 3).wrapping_add(2));
        let room = alike(|| v::meter_room(a, cap), || table::has_room(a, cap));
        seen.answer(["a table with room", "a table that grows first", "a table past 64 bits"], room);
        alike(|| v::meter_grow(a, cap), || table::grown(a, cap));
        alike(|| or_none(|| v::meter_regrow(a, at, c)), || table::recharged(a, at, c));
        alike(|| v::meter_charge(a, b), || table::charged(a, b));
        alike(|| v::meter_fold(a, b), || table::charged(a, b));
        alike(|| v::meter_rebill(a, cap, b), || table::rebilled(a, cap, b));
        alike(|| v::meter_hold(cap, a, b), || table::held(cap, a, b));
        let inner = d.below(2) == 0;
        let owns = alike(|| v::meter_owns(a, at, inner, c), || table::owns(a, at, inner, c));
        seen.note("a block of the frame", owns);
        seen.note("a block of another", !owns);
    }
    seen.each_at_least(500);
}
