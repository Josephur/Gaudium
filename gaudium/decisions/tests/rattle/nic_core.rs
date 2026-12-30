//! `nic_core` and `device_block`: every state of a core with every event, and the windows, rows and words it is given.
use super::{alike, near, num, or_none, Reached};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_rattle::safety::nic_core as nic;

const STATES: [v::NcCore; 5] = [v::NcCore::NcOff, v::NcCore::NcReady, v::NcCore::NcConfigured, v::NcCore::NcFailed, v::NcCore::NcLost];
const EVENTS: [v::NcEvent; 6] =
    [v::NcEvent::NcVerified, v::NcEvent::NcConfigOk, v::NcEvent::NcAnswer, v::NcEvent::NcTrouble, v::NcEvent::NcSilent, v::NcEvent::NcStop];
const ASKS: [v::NcAsk; 4] = [v::NcAsk::NcAskPing, v::NcAsk::NcAskConfig, v::NcAsk::NcAskWork, v::NcAsk::NcAskStop];

fn number(s: v::NcCore) -> u8 {
    STATES.iter().position(|&t| t == s).unwrap() as u8
}

#[test]
fn every_state_of_a_core_steps_alike() {
    for s in STATES {
        for (e, &event) in EVENTS.iter().enumerate() {
            alike(|| number(v::nc_core_step(s, event)), || nic::core_step(number(s), e as u8));
        }
        for (a, &ask) in ASKS.iter().enumerate() {
            alike(|| v::nc_admits(s, ask), || nic::admits(number(s), a as u8));
        }
        for seen in [false, true] {
            alike(|| number(v::nc_settle(s, seen)), || nic::settle(number(s), seen));
        }
        alike(|| v::nc_quiet(s), || nic::quiet(number(s)));
    }
    // what is no state, no event and no request is refused in Rattle. Rust has no such value
    for other in 0..=255u8 {
        for state in 0..=255u8 {
            if state > 4 || other > 5 {
                assert_eq!(nic::core_step(state, other), 255);
            }
            assert!(!(nic::admits(state, other) && (state > 4 || other > 3)));
        }
        assert!(other < 5 || !nic::quiet(other));
    }
}

#[test]
fn windows_rows_and_words_are_the_same() {
    let (mut d, mut seen) = (Dice(0x71c), Reached::default());
    for _ in 0..60_000 {
        // a window of the card, any number, or none
        let span = if d.below(2) == 0 { 1 << (12 + d.below(17)) } else { num(&mut d) };
        let (addr, len) = (num(&mut d), if d.below(2) == 0 { span / (1 + d.below(5) as u64) } else { num(&mut d) });
        let inside = alike(|| or_none(|| v::nc_in_window(addr, len, span)), || nic::in_window(addr, len, span));
        seen.answer(["in one window", "over the end of a window", "a window past 64 bits"], inside);
        let placed = alike(|| or_none(|| v::nc_window_place(addr, len, span)), || nic::window_place(addr, len, span));
        seen.note("moved into the next window", placed.is_some_and(|at| at != addr));
        alike(|| or_none(|| v::nc_window_room(len)), || nic::window_room(len));
        alike(|| v::nc_piece_len(addr, len, span), || nic::piece_len(addr, len, span));

        let (a, b, c) = (num(&mut d), num(&mut d), num(&mut d));
        alike(|| or_none(|| v::nc_row_off(a, b)), || nic::row_off(a, b));
        alike(|| or_none(|| v::nc_rows_bytes(a, b)), || nic::row_off(a, b));
        alike(|| or_none(|| v::fr_obj_offset(a, b)), || nic::row_off(a, b));
        alike(|| or_none(|| v::nc_bf16_row(a)), || nic::row_off(a, 2));
        let room = near(&mut d, a.wrapping_mul(b));
        let fits = alike(|| v::nc_count_fits(a, b, room), || nic::count_fits(a, b, room));
        seen.note("items that fit", fits);
        seen.note("items that do not", !fits);
        let launched = near(&mut d, a.wrapping_add(c));
        let fresh = alike(|| or_none(|| v::nc_fresh(a, launched, c)), || nic::fresh(a, launched, c));
        seen.answer(["a buffer still the step's", "a buffer written again", "a launch past 64 bits"], fresh);
        alike(|| or_none(|| v::rd_row_bytes(a, b, c)), || nic::summary_row(a, b, c));
        let (head, t) = (num(&mut d), num(&mut d));
        let row = alike(|| or_none(|| v::rd_q_row(a, head, t, b, c)), || nic::query_row(a, head, t, b, c));
        seen.note("a query row", row.is_some());
        let word = [1, 2, 4, 8, b][d.below(5)];
        let size = near(&mut d, a.wrapping_mul(word).wrapping_add(word));
        let readable = alike(|| or_none(|| v::fr_obj_readable(a, word, size)), || nic::word_inside(a, word, size));
        seen.answer(["a word inside its block", "a word outside its block", "a word past 64 bits"], readable);
    }
    seen.each_at_least(500);
}
