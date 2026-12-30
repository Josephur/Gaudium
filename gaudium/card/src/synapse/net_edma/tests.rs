//! Tests of the network DMA commands and of the ring they go through.

use super::*;


#[test]
fn command_bytes_match_the_card_validated_vector() {
    // the words the site probe printed for this copy before it was run on the card
    let w = encode_copy(0x1001_6002_780c_8000, 0x1001_6001_780c_8000, 64 * 1024, 0xfc50_3e80);
    assert_eq!(
        w,
        [
            0x0020_0046, 0x4503_e801, 0x0000_002a, 0x0001_0000, 0x780c_8000, 0x1001_6002,
            0x780c_8000, 0x0001_6001
        ]
    );
}

#[test]
fn a_range_is_cut_into_commands_that_cover_it_exactly() {
    let gib = 1u64 << 30;
    let cmds = plan_commands(&[(0x1000_0000_0000, 0x1001_0000_0000, 2 * gib + 4096)], 4096).unwrap();
    assert_eq!(cmds.len(), 3);
    let mut next = (0x1000_0000_0000u64, 0x1001_0000_0000u64);
    let mut total = 0u64;
    for &(s, d, n) in &cmds {
        assert_eq!((s, d), next);
        assert!(n as u64 <= gib && n % 4 == 0);
        next = (s + n as u64, d + n as u64);
        total += n as u64;
    }
    assert_eq!(total, 2 * gib + 4096);
}

#[test]
fn ranges_the_engines_may_not_copy_are_refused() {
    let ok = (0x1000_0000u64, 0x2000_0000u64, 8192u64);
    assert!(plan_commands(&[ok], 4096).is_ok());
    // overlap, odd size, odd address, under the smallest trial, another address region
    assert!(plan_commands(&[(0x1000, 0x1800, 4096)], 4096).is_err());
    assert!(plan_commands(&[(ok.0, ok.1, 8190)], 4096).is_err());
    assert!(plan_commands(&[(ok.0 + 2, ok.1, 8192)], 4096).is_err());
    assert!(plan_commands(&[(ok.0, ok.1 + 1, 8192)], 4096).is_err());
    assert!(plan_commands(&[(ok.0, ok.1, 2048)], 4096).is_err());
    assert!(plan_commands(&[(ok.0, ok.1 | (1 << 57), 8192)], 4096).is_err());
    assert!(plan_commands(&[(ok.0, ok.1 | (1 << 56), 8192)], 4096).is_err());
    // a long range whose last command would be smaller than the smallest trial
    assert!(plan_commands(&[(0x1000_0000_0000, 0x1001_0000_0000, (1 << 30) + 4)], 4096).is_err());
    // two ranges of one copy: a destination over another destination, or over a source
    assert!(plan_commands(&[(0x1000_0000, 0x2000_0000, 8192), (0x3000_0000, 0x2000_1000, 8192)], 4096).is_err());
    assert!(plan_commands(&[(0x1000_0000, 0x2000_0000, 8192), (0x2000_1000, 0x4000_0000, 8192)], 4096).is_err());
    // a destination that starts inside an earlier source, and a source inside an earlier
    // destination
    assert!(plan_commands(&[(0x1000_0000, 0x2000_0000, 8192), (0x3000_0000, 0x1000_1000, 8192)], 4096).is_err());
    assert!(plan_commands(&[(0x1000_0000, 0x2000_0000, 8192), (0x2000_1000, 0x3000_0000, 8192)], 4096).is_err());
    // sources may share bytes; ranges that only touch are fine
    assert!(plan_commands(&[(0x1000_0000, 0x2000_0000, 8192), (0x1000_0000, 0x3000_0000, 8192)], 4096).is_ok());
    assert!(plan_commands(&[(0x1000_0000, 0x2000_0000, 8192), (0x1000_2000, 0x2000_2000, 8192)], 4096).is_ok());
    // an empty range is nothing to copy, not an error
    assert_eq!(plan_commands(&[(ok.0, ok.1, 0)], 4096).unwrap().len(), 0);
}

#[test]
fn commands_never_cross_a_scheduler_block_or_the_ring_end() {
    // the measured geometry: blocks of 256 bytes, units of 4
    assert!(ne_geometry_ok(RING_BYTES, 256, CMD_BYTES, 4));
    let slots = ne_ring_slots(RING_BYTES, CMD_BYTES);
    assert_eq!(slots, 8192);
    for n in (0..3 * slots).step_by(7).chain([slots - 1, slots, slots + 1, 2 * slots - 1]) {
        let off = ne_cmd_off(ne_cmd_slot(n, slots), CMD_BYTES);
        assert!(off + CMD_BYTES <= RING_BYTES);
        assert_eq!(off / 256, (off + CMD_BYTES - 1) / 256, "command {n} crosses a block");
    }
    // geometries that would let a command cross a block are refused
    assert!(!ne_geometry_ok(RING_BYTES, 48, CMD_BYTES, 4));
    assert!(!ne_geometry_ok(RING_BYTES, 256, CMD_BYTES, 24));
    assert!(!ne_geometry_ok(CMD_BYTES, 32, CMD_BYTES, 4));
}

#[test]
fn a_submission_fits_the_counter_and_never_laps_the_ring() {
    let slots = ne_ring_slots(RING_BYTES, CMD_BYTES);
    let room = ne_batch_room(slots);
    assert_eq!(room, slots - 1);
    for signals in 1..=8u64 {
        for left in [1u64, 129, 8191, 8192, 100_000] {
            let n = ne_batch_cmds(left, signals, COUNT_MAX, room);
            assert!(n >= 1 && n <= left && n <= room);
            assert!(ne_batch_target(n, signals) <= COUNT_MAX);
        }
    }
    // today's values: three signals per command gives 10,922 commands per count, so the
    // ring's room is the bound
    assert_eq!(ne_batch_cmds(100_000, 3, COUNT_MAX, room), 8191);
}

#[test]
fn the_transport_dies_for_good_and_keeps_live_memory() {
    let mut s = NeState::NeIdle;
    s = ne_step(s, NeEv::NeSubmit);
    assert!(!ne_may_submit(s) && !ne_may_free(s));
    s = ne_step(s, NeEv::NeDone);
    assert!(ne_may_submit(s) && ne_may_free(s));
    // a timeout while a submission is in flight
    let dead = ne_step(ne_step(s, NeEv::NeSubmit), NeEv::NeTimeout);
    for ev in [NeEv::NeSubmit, NeEv::NeDone, NeEv::NeTimeout, NeEv::NeOver, NeEv::NeFault, NeEv::NeSuspect] {
        let after = ne_step(dead, ev);
        assert!(!ne_may_submit(after) && !ne_may_free(after));
    }
    // a fault with nothing in flight ends it, and its memory may go
    let quiet = ne_step(s, NeEv::NeFault);
    assert!(!ne_may_submit(quiet) && ne_may_free(quiet));
    // evidence that a command misbehaved ends it and keeps its memory, whatever it was
    for from in [s, ne_step(s, NeEv::NeSubmit), quiet, dead] {
        let live = ne_step(from, NeEv::NeSuspect);
        assert!(!ne_may_submit(live) && !ne_may_free(live));
    }
}
