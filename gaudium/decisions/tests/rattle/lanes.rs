//! `lanes`: every state of a slot with every event, the rows of a step, and the memory of any number of slots.
use super::{alike, near, num, or_none, Reached};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_rattle::safety::{lanes, slabs};

const STATES: [v::LaneState; 4] = [v::LaneState::LnFree, v::LaneState::LnPrefill, v::LaneState::LnDecode, v::LaneState::LnDrain];
const EVENTS: [v::LaneEvent; 5] =
    [v::LaneEvent::EvLnAdmit, v::LaneEvent::EvLnPrefilled, v::LaneEvent::EvLnFinish, v::LaneEvent::EvLnFail, v::LaneEvent::EvLnRelease];

#[test]
fn every_state_of_a_slot_steps_alike() {
    for (s, state) in STATES.into_iter().enumerate() {
        for (e, event) in EVENTS.into_iter().enumerate() {
            let next = alike(|| v::ln_step(state, event) as u8, || lanes::step(s as u8, e as u8));
            let allowed = alike(|| v::ln_allows(state, event), || lanes::allows(s as u8, e as u8));
            assert_eq!(allowed, next != s as u8);
        }
        for have in 0..4 {
            for offered in 0..4 {
                alike(|| v::ln_fork_takes(state, have, offered), || lanes::takes_from(s as u8, have, offered));
            }
        }
    }
    // what is no state and no event is refused in Rattle. Rust has no such value
    for state in 0..=255u8 {
        for event in 0..=255u8 {
            if state > 3 || event > 4 {
                assert!(lanes::step(state, event) == 255 && !lanes::allows(state, event));
            }
        }
    }
}

#[test]
fn the_cursor_advances_by_every_emitted_row_that_fits() {
    for (cursor, emitted, rows, expected) in [
        (70, 9, 8, Some(78)),
        (70, 8, 8, Some(78)),
        (70, 7, 8, Some(77)),
        (70, 9, 0, Some(70)),
        (u64::MAX - 1, 2, 1, Some(u64::MAX)),
        (u64::MAX, 1, 1, None),
    ] {
        let next = alike(|| or_none(|| v::ln_lane_cursor_next(cursor, emitted, rows)), || lanes::next_row(cursor, emitted, rows));
        assert_eq!(next, expected);
    }
}

#[test]
fn each_buffer_gets_its_own_aligned_stride() {
    let largest_stride = u64::MAX - 255;
    for (n, bytes, expected) in [
        (3, 0, Some(768)),
        (3, 1, Some(768)),
        (3, 256, Some(768)),
        (3, 257, Some(1536)),
        (1, largest_stride, Some(largest_stride)),
        (2, largest_stride, None),
        (0, largest_stride, Some(0)),
        (0, largest_stride + 1, None),
        (0, u64::MAX, None),
    ] {
        let total = alike(|| or_none(|| v::ln_lane_io_bytes(n, bytes)), || lanes::buffers_with(0, n, bytes));
        assert_eq!(total, expected);
    }
    for (before, bytes, expected) in [(1, 257, Some(513)), (u64::MAX - 256, 0, Some(u64::MAX)), (largest_stride, 1, None)] {
        let total = alike(|| or_none(|| v::ln_lane_bufs_add(before, bytes)), || lanes::buffers_with(before, 1, bytes));
        assert_eq!(total, expected);
    }
}

#[test]
fn slot_memory_checks_only_the_products_the_plan_uses() {
    let arena = alike(|| or_none(|| v::ln_lane_arena_bytes(u64::MAX, 1, 1)), || lanes::arena_bytes(u64::MAX, 1, 1));
    assert_eq!(arena, Some(u64::MAX));
    let kept = alike(|| or_none(|| v::ln_lane_pfx_bytes(u64::MAX, 2, 0)), || lanes::kept_bytes(u64::MAX, 2, 0));
    assert_eq!(kept, None);
}

#[test]
fn rows_and_memory_of_slots_are_the_same() {
    let (mut d, mut seen) = (Dice(0x5107a), Reached::default());
    for _ in 0..80_000 {
        let any = d.below(3) == 0;
        let size = |d: &mut Dice, most: usize| if any { num(d) } else { d.below(most) as u64 };
        let (n, a, b, c) = (size(&mut d, 300), size(&mut d, 1 << 30), size(&mut d, 1 << 30), size(&mut d, 64));
        alike(|| or_none(|| v::ln_lane_cursor_next(a, b, c)), || lanes::next_row(a, b, c));
        alike(|| or_none(|| v::ln_stage_cursor(n, c)), || lanes::stage_off(n, c));
        alike(|| or_none(|| v::ln_pack_end(a, b)), || lanes::pack_end(a, b));
        let (most, batched) = (near(&mut d, n), d.below(4) != 0);
        alike(|| v::ln_served_lanes(n, most, batched), || lanes::served(n, most, batched));
        let bytes = alike(|| or_none(|| v::ln_lane_arena_bytes(a, b, n)), || lanes::arena_bytes(a, b, n));
        seen.note("memory of all slots", bytes.is_some());
        seen.note("memory past 64 bits", bytes.is_none());
        alike(|| or_none(|| v::ln_lane_pfx_bytes(c, a, n)), || lanes::kept_bytes(c, a, n));
        alike(|| or_none(|| v::ln_lane_pfx_ask(c, n)), || lanes::beside(n, c, 0));
        alike(|| or_none(|| v::ln_kv_arena_total(a, b)), || lanes::beside(1, a, b));
        alike(|| or_none(|| v::ln_lane_buf_bytes(a)), || slabs::buffer_bytes(a));
        alike(|| or_none(|| v::ln_lane_bufs_add(b, a)), || lanes::buffers_with(b, 1, a));
        alike(|| or_none(|| v::ln_lane_io_bytes(n, c)), || lanes::buffers_with(0, n, c));
        let total = near(&mut d, n.wrapping_mul(a).wrapping_add(b));
        alike(|| or_none(|| v::ln_plan_shared(total, n, a)), || lanes::shared(total, n, a));

        // few values, so that slots tie
        let offer = |d: &mut Dice| {
            let mut one = || if any { num(d) } else { d.below(3) as u64 };
            lanes::Offer { gain: one(), loss: one(), shared: one(), used: one() }
        };
        let (x, y) = (offer(&mut d), offer(&mut d));
        let better = alike(|| or_none(|| v::ln_route_better(x.gain, x.loss, x.shared, x.used, y.gain, y.loss, y.shared, y.used)), || lanes::better(&x, &y));
        seen.answer(["the better slot", "not the better slot", "rows past 64 bits"], better);
    }
    seen.each_at_least(500);
}
