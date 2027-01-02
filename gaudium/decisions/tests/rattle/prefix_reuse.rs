//! `prefix_reuse`, `kv_pool` and what `prefix_park` skips: whole runs of a slot, and every other decision at its limits.
use super::{alike, near, num, or_none, Reached};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_rattle::safety::{prefix_reuse as reuse, snapshot_slots as slots};

fn numbers(s: v::PcSlot) -> reuse::Slot {
    let (state, tiles) = match s {
        v::PcSlot::PcEmpty => (0, 0),
        v::PcSlot::PcWriting(t) => (1, t),
        v::PcSlot::PcHeld(t) => (2, t),
    };
    reuse::Slot { state, tiles }
}

/// A run of requests over one slot: written, finished or not, ended early, kept or dropped for the next prompt.
#[test]
fn a_slot_lives_the_same() {
    let (mut d, mut seen) = (Dice(0x5107), Reached::default());
    for _ in 0..20_000 {
        let tile = if d.below(8) == 0 { 1 << 62 } else { 1 << d.below(12) };
        let mut s = v::PcSlot::PcEmpty;
        for _ in 0..1 + d.below(16) {
            let tiles = if d.below(20) == 0 { num(&mut d) } else { d.below(12) as u64 };
            let before = numbers(s);
            let next = match d.below(4) {
                0 => v::pc_begin_write(s, tiles),
                1 => {
                    alike(|| numbers(v::pc_commit_done(s, tiles)), || reuse::commit_done(before, tiles));
                    v::pc_commit_done(s, tiles)
                }
                2 => {
                    alike(|| numbers(v::pc_abort(s)), || reuse::abort(before));
                    v::pc_abort(s)
                }
                _ => {
                    let cap = near(&mut d, before.tiles.wrapping_mul(tile));
                    let kept = alike(|| or_none(|| numbers(v::pc_retain(s, cap, tile))), || Some(reuse::retain(before, cap, tile)).filter(|s| s.state != 255));
                    seen.note("a position kept for the next prompt", kept.is_some_and(|k| k.state == 2));
                    seen.note("a position dropped", before.state == 2 && kept.is_some_and(|k| k.state == 0));
                    seen.note("a position past 64 bits", kept.is_none());
                    if kept.is_none() { v::PcSlot::PcEmpty } else { v::pc_retain(s, cap, tile) }
                }
            };
            for flags in 0..4u8 {
                let (resumed, same_tile) = (flags & 1 != 0, flags & 2 != 0);
                alike(|| v::pc_victim_class(next, resumed, same_tile), || reuse::victim_class(numbers(next).state, resumed, same_tile));
            }
            assert_eq!(v::pc_readable(next), numbers(next).state == 2);
            seen.note("a position held behind its tile", before.state == 1 && numbers(next).state == 2);
            s = next;
        }
    }
    seen.each_at_least(100);
}

#[test]
fn where_a_prompt_goes_on_is_the_same() {
    let (mut d, mut seen) = (Dice(0x9e05e), Reached::default());
    for _ in 0..60_000 {
        let (a, b, c) = (num(&mut d), num(&mut d), num(&mut d));
        let class = d.below(5) as u64;
        alike(|| v::pc_may_take(a, class, b), || reuse::may_take(a, class, b));
        let (cost, other) = (near(&mut d, a), if d.below(2) == 0 { class } else { d.below(5) as u64 });
        alike(|| v::pc_victim_better(class, a, other, cost), || reuse::better_victim(class, a, other, cost));
        let prompt = near(&mut d, a.wrapping_mul(b));
        let capture = alike(|| or_none(|| v::pc_capture_ok(a, c, prompt, b)), || reuse::may_capture(a, c, prompt, b));
        seen.answer(["a state kept", "a state not kept", "a state past 64 bits"], capture);
        alike(|| or_none(|| v::pc_boundary(a, b)), || reuse::boundary(a, b));
        alike(|| v::pc_anchor_tiles(a, b), || reuse::anchor_tiles(a, b, v::pc_tail_guard()));
        let same = d.below(2) == 0;
        alike(|| v::pc_image_limit(same, a, b, c), || reuse::image_limit(same, a, b, c));
        let ring = near(&mut d, c);
        alike(|| v::pc_ring_after(a, b, c, ring), || reuse::ring_from(a, b, c, ring));

        // a place to go on from: sizes as prompts have them, and any
        let tile = if d.below(8) == 0 { num(&mut d) } else { 1 << d.below(12) };
        let at = if d.below(8) == 0 { a } else { tile.wrapping_mul(d.below(40) as u64) };
        let [shared, long, mtp_upto, ring_upto, saved] = [(); 5].map(|_| if d.below(4) == 0 { near(&mut d, at) } else { at.saturating_add(d.below(9) as u64) });
        let (mtp, needs_ring) = (d.below(2) == 0, d.below(2) == 0);
        let on = alike(
            || v::pfx_reuse_valid(at, shared, long, tile, mtp, mtp_upto, needs_ring, ring_upto),
            || reuse::may_resume(at, shared, long, tile, mtp, mtp_upto, needs_ring, ring_upto, u64::MAX),
        );
        let from_memory = alike(|| v::hc_resume_valid(at, shared, long, tile, saved), || reuse::may_resume(at, shared, long, tile, false, 0, false, 0, saved));
        for (yes, no, it) in [("goes on", "starts anew", on), ("goes on from host memory", "host memory has too little", from_memory)] {
            seen.note(yes, it);
            seen.note(no, !it);
        }

        let (readable, held, parked) = (d.below(4) != 0, d.below(20) as u64, d.below(20) as u64);
        let rows = near(&mut d, held.wrapping_mul(tile));
        let first = alike(|| v::pk_save_first(readable, rows, held, tile, parked), || reuse::save_first(readable, rows, held, tile, parked));
        seen.note("a save that skips tiles", first > 0);
        alike(|| v::pk_restore_from(rows, tile, held), || reuse::restore_from(rows, tile, held));
        let (offered, best) = (near(&mut d, a), near(&mut d, a));
        alike(|| v::pk_restore_pick(readable, best, offered, a), || reuse::may_restore(readable, best, offered, a));
        alike(|| v::hc_can_evict(class, same, mtp), || reuse::may_evict(class, same, mtp));

        // the pool of host blocks keeps its count as the decoder's slots do
        let count = |p: v::PoolAcct| match p {
            v::PoolAcct::PoolAcct(used, free) => (used, free),
        };
        alike(|| or_none(|| count(v::pool_alloc(v::PoolAcct::PoolAcct(a, b), c))), || slots::pool_acquire(a, b, c));
        alike(|| or_none(|| count(v::pool_free(v::PoolAcct::PoolAcct(a, b), c))), || slots::pool_release(a, b, c));
        alike(|| v::pool_can_alloc(v::PoolAcct::PoolAcct(a, b), c), || c <= b);
    }
    seen.each_at_least(500);
}

#[test]
fn transient_read_matches_rattle() {
    for full in [0, 128, 1024, 4096, u64::MAX] {
        for resident in [0, 16, 32, 64, 128, 1024, full, u64::MAX] {
            for rows in (0..=1025).chain([full, resident, u64::MAX]) {
                alike(
                    || v::pc_transient_read(rows, full, resident),
                    || reuse::transient_read(rows, full, resident),
                );
                for limit in [0, 1, 16, u64::MAX] {
                    alike(
                        || v::pc_short_read(rows, full, resident, limit),
                        || reuse::short_read(rows, full, resident, limit),
                    );
                }
            }
        }
    }
}

#[test]
fn physical_width_matches_rattle() {
    let edges = [0, 1, 16, 17, 45, 64, 127, 128, 129, 1023, 1024, 1025, u64::MAX - 1, u64::MAX];
    for real in edges {
        for cap in edges {
            for canon in edges {
                for res in edges {
                    let got = alike(
                        || v::pc_physical_width(real, cap, canon, res),
                        || reuse::physical_width(real, cap, canon, res),
                    );
                    if real <= canon && canon <= cap {
                        assert!(real <= got && got <= cap);
                    }
                }
            }
        }
    }
    let (mut d, mut seen) = (Dice(0x1684), Reached::default());
    for _ in 0..60_000 {
        let cap = if d.below(4) == 0 { num(&mut d) } else { [0, 64, 512, 1024, 4096][d.below(5)] };
        let real = if d.below(8) == 0 { 0 } else { near(&mut d, cap) };
        let canon = if real <= cap {
            let span = cap - real;
            match span.checked_add(1) {
                Some(n) => real + d.next() % n,
                None => d.next(),
            }
        } else {
            num(&mut d)
        };
        let res = match d.below(5) {
            0 => 0,
            1 => cap,
            2 => near(&mut d, real),
            3 => near(&mut d, cap),
            _ => num(&mut d),
        };
        let got = alike(
            || v::pc_physical_width(real, cap, canon, res),
            || reuse::physical_width(real, cap, canon, res),
        );
        let takes_resident = real > 0 && res > 0 && res >= real && res <= cap;
        seen.note("resident width chosen", takes_resident && got == res);
        seen.note("zero real fallback", real == 0 && got == canon);
        seen.note("zero resident fallback", real > 0 && res == 0 && got == canon);
        seen.note("too-narrow resident fallback", real > 0 && res > 0 && res < real && got == canon);
        seen.note("over-capacity resident fallback", real > 0 && res > cap && got == canon);
    }
    seen.each_at_least(500);
}

#[test]
fn resident_width_obeys_the_prepared_range() {
    use gaudium_rattle::safety::snapshot_mem;
    for end in [32_768, u64::MAX] {
        for rows in [17, 32, 37, 45, 127, 128] {
            for pos in [end - rows, end - rows + 1, end] {
                let fits = alike(
                    || v::kv_range_inside(pos, rows, end),
                    || snapshot_mem::range_inside(pos, rows, end),
                );
                assert_eq!(fits, u128::from(pos) + u128::from(rows) <= u128::from(end));
                let width = if fits { 128 } else { 1024 };
                for cap in [rows, 128, 1023, 1024] {
                    let got = alike(
                        || v::pc_physical_width(rows, cap, rows, width),
                        || reuse::physical_width(rows, cap, rows, width),
                    );
                    assert_eq!(got, if width <= cap { width } else { rows });
                }
            }
        }
    }
}
