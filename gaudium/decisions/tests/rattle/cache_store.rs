//! `host_cache`, its books: whole lives of an entry, the tiles of the card that are still an entry's, and the bytes that
//! a save may take.
use super::{alike, near, num, or_none, Reached};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_rattle::safety::cache_store::{self as store, Entry, Tiles};

fn numbers(e: v::HcEntry) -> Entry {
    let (state, tiles, upto) = match e {
        v::HcEntry::HcVacant => (0, 0, 0),
        v::HcEntry::HcHeld(t) => (1, t, 0),
        v::HcEntry::HcWriting(t, u) => (2, t, u),
        v::HcEntry::HcReading(t) => (3, t, 0),
    };
    Entry { state, tiles, upto }
}

#[test]
fn an_entry_lives_the_same() {
    let (mut d, mut seen) = (Dice(0xe47), Reached::default());
    for _ in 0..15_000 {
        let mut e = v::HcEntry::HcVacant;
        for _ in 0..1 + d.below(24) {
            let (n, was) = (if d.below(9) == 0 { num(&mut d) } else { d.below(12) as u64 }, numbers(e));
            let next = match d.below(6) {
                0 => {
                    alike(|| numbers(v::hc_begin_write(e, n)), || store::begin_write(&was, n));
                    v::hc_begin_write(e, n)
                }
                1 => {
                    alike(|| numbers(v::hc_end_write(e, n)), || store::end_write(&was, n));
                    v::hc_end_write(e, n)
                }
                2 => {
                    alike(|| numbers(v::hc_begin_read(e)), || store::begin_read(&was));
                    v::hc_begin_read(e)
                }
                3 => {
                    let ok = d.below(3) != 0;
                    alike(|| numbers(v::hc_read_done(e, ok)), || store::read_done(&was, ok));
                    v::hc_read_done(e, ok)
                }
                4 => {
                    alike(|| numbers(v::hc_truncate(e, n)), || store::truncate(&was, n));
                    v::hc_truncate(e, n)
                }
                _ if d.below(3) == 0 => {
                    alike(|| numbers(v::hc_abort(e)), || store::abort(&was));
                    v::hc_abort(e)
                }
                _ => e,
            };
            let now = numbers(next);
            let read = alike(|| v::hc_may_read(next, n), || store::may_read(&now, n));
            alike(|| v::hc_pins(next) > 0 || v::hc_busy(next), || store::in_use(&now));
            assert_eq!(v::hc_tiles(next), now.tiles);
            seen.note("an entry that may be read", read);
            seen.note("an entry written", was.state == 2 && now.state == 1);
            seen.note("an entry read", now.state == 3);
            seen.note("an entry dropped", was.state != 0 && now.state == 0);
            e = next;
        }
    }
    seen.each_at_least(1_000);
}

#[test]
fn tiles_and_bytes_are_counted_alike() {
    let (mut d, mut seen) = (Dice(0xb00c), Reached::default());
    for _ in 0..80_000 {
        let few = d.below(3) != 0;
        let tile = |d: &mut Dice| if few { d.below(16) as u64 } else { num(d) };
        let [lo, hi, from, to] = [(); 4].map(|_| tile(&mut d));
        let was = Tiles { lo, hi };
        let after = alike(|| Tiles { lo: v::hc_clean_lo(lo, hi, from, to), hi: v::hc_clean_hi(lo, hi, from, to) }, || store::clean_after(&was, from, to));
        seen.note("tiles still an entry's", after.lo < after.hi);
        alike(|| Tiles { lo: v::hc_clean_join_lo(lo, hi, from, to), hi: v::hc_clean_join_hi(lo, hi, from, to) }, || store::clean_with(&was, from, to));
        let (a, b, c) = (num(&mut d), num(&mut d), num(&mut d));
        alike(|| or_none(|| Tiles { lo: v::hc_written_lo(a, c), hi: v::hc_written_hi(b, c) }), || store::written_tiles(a, b, c));

        let held = near(&mut d, a.wrapping_mul(b));
        let cache = near(&mut d, a);
        let save = alike(|| or_none(|| v::hc_save_ok(a, b, held, cache)), || store::may_save(a, b, held, cache));
        seen.answer(["rows that may be saved", "rows that are not there", "rows past 64 bits"], save);
        let need = near(&mut d, a.wrapping_add(b));
        let room = alike(|| v::hc_room(need, a, b) as u8, || store::room(need, a, b));
        for (what, code) in [("a save that fits", 0), ("a save that evicts", 1), ("a save refused", 2)] {
            seen.note(what, room == code);
        }
        let limited = d.below(2) == 0;
        alike(|| v::hc_chain_step(a, limited, b, c), || store::under_limit(a, limited, b, c));
        alike(|| v::hc_beside_pinned(a, cache), || store::without(a, cache));
        alike(|| v::hm_fresh(a, cache), || store::without(a, cache));
        alike(|| v::hm_left(a, cache), || store::without(a, cache));
        alike(|| or_none(|| v::hc_take_now(need, a, b)), || Some(store::take_now(need, a, b)));
        let back = alike(|| v::hc_spares_return(need, a, b, c), || store::spares_return(need, a, b, c));
        seen.note("spare memory given back", back);
        alike(|| or_none(|| v::hc_spare_credit(a, b, c)), || store::spare_credit(a, b, c));

        let small = |d: &mut Dice| d.below(1 << 20) as u64;
        let [upto, have, bytes, kept, saved, state, ring] = [(); 7].map(|_| if few { small(&mut d) } else { num(&mut d) });
        let need = alike(
            || or_none(|| v::hc_save_need(upto, have, bytes, kept, saved, state, limited, ring)),
            || store::save_need(upto, have, bytes, kept, saved, state, limited, ring),
        );
        seen.note("a need in bytes", need.is_some());
        seen.note("a need past 64 bits", need.is_none());
        alike(|| or_none(|| v::hc_restore_bytes(upto, bytes, state, limited, ring)), || store::restore_bytes(upto, bytes, state, limited, ring));
        let (at, cap) = (near(&mut d, kept), near(&mut d, saved));
        let due = alike(|| v::hc_state_due(limited, at, kept, saved, cap), || store::state_due(limited, at, kept, saved, cap));
        let keeps = alike(|| v::hc_state_kept(cap, saved, at, kept), || store::state_kept(cap, saved, at, kept));
        seen.note("a state copied", due);
        seen.note("a state kept", keeps);
    }
    seen.each_at_least(1_000);
}
