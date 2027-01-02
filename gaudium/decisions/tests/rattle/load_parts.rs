//! Whether a load goes on without a part, and the route words of a step: the same answers in Rust and in Rattle.
use super::{alike, near, num};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_rattle::safety::load_parts as rt;

#[test]
fn only_explicit_switches_can_prepare_tiles_and_invalid_bytes_are_refused() {
    let check = |raw: &[u8]| alike(|| v::prepare_ahead_switch(raw), || rt::ahead_switch(raw));
    assert_eq!(check(b""), None);
    for word in [b"0".as_slice(), b"1", b"true", b"false"] {
        for mask in 0..(1 << word.len()) {
            let mut raw = word.to_vec();
            for (i, b) in raw.iter_mut().enumerate() {
                if mask & (1 << i) != 0 { *b = b.to_ascii_uppercase(); }
            }
            assert_eq!(check(&raw), Some(word == b"1" || word == b"true"));
        }
        for i in 0..word.len() {
            let mut raw = word.to_vec();
            for b in 0..=255 {
                raw[i] = b;
                check(&raw);
            }
        }
    }
    for mask in 0..8 {
        let [wide, cached, sync] = [1, 2, 4].map(|bit| mask & bit != 0);
        for request in [None, Some(false), Some(true)] {
            alike(|| v::waiting_programs(request, wide, cached, sync) as u8,
                  || rt::waiting(request, wide, cached, sync));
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
