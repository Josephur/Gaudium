//! Whether a load goes on without a part, and the route words of a step: the same answers in Rust and in Rattle.
use super::{alike, near, num};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_rattle::safety::load_parts as rt;

#[test]
fn both_check_the_routed_images_and_session_bytes() {
    for case in 0..16 {
        let [wide, reports, mme, nic] = [1, 2, 4, 8].map(|bit| case & bit != 0);
        alike(|| v::routed_copy_matches(wide, reports, mme, nic), || rt::routed_copy_matches(wide, reports, mme, nic));
    }
    let mut dice = Dice(1706);
    for turn in 0..10_000 {
        let wanted = if turn % 5 == 0 { 0 } else { num(&mut dice) };
        for nic in [None, Some(0), Some(wanted), Some(near(&mut dice, wanted)), Some(u64::MAX)] {
            for reports in [false, true] {
                alike(|| v::session_wide_bytes(wanted, reports, nic), || rt::session_wide(wanted, reports, nic));
            }
        }
    }
}

#[test]
fn both_leave_out_the_same_parts() {
    for case in 0..8 {
        let [commands, window, left] = [1, 2, 4].map(|bit| case & bit != 0);
        alike(|| v::part_left_out(commands, window, left), || rt::left_out(commands, window, left));
    }
}

#[test]
fn both_take_the_same_route_words() {
    let mut d = Dice(748);
    for turn in 0..100_000 {
        let own = num(&mut d);
        let (needed, again) = (near(&mut d, own), turn % 4 != 0);
        let taken = alike(|| v::route_words_to_take(own, needed, again), || rt::words_to_take(own, needed, again));
        assert_eq!(taken, if !again { Some(needed) } else if needed <= own { Some(0) } else { None });
    }
}
