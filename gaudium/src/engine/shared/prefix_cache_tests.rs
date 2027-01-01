//! Tests of prefix reuse across requests.

use crate::decisions::pc_reads_resume_slot;
use super::*;

const T: u64 = 512;

fn cache(slots: u64) -> PrefixCache {
    PrefixCache::new(T, slots, 1, true, 0)
}

fn prompt(n: usize, salt: i32) -> Vec<i32> {
    (0..n as i32).map(|i| i.wrapping_mul(31) ^ salt).collect()
}

/// Runs a whole request on the table: plan, every tile, the end.
fn run(c: &mut PrefixCache, p: &[i32], images: &[ImageId], wanted: bool) -> Plan {
    let plan = c.plan(p, images, wanted, false);
    c.tiles_done(p, images, p.len() as u64 / T);
    c.prefill_end(p, images, p.len() as u64);
    c.request_end(true, p.len() as u64 + 600);
    plan
}

#[test]
fn the_counters_of_a_workers_store_arrive_as_they_were_sent() {
    use crate::engine::shared::tier_report::{Rates, Tier, TierFacts, TierReport};
    let c = crate::cache_ram::CacheStats {
        budget_bytes: 1, held_bytes: 2, entries: 3, held_rows: 4, held_states: 5, saves: 6, save_bytes: 7, save_s: 8.5,
        restores: 9, restore_bytes: 10, restore_s: 11.5, evictions: 12, refused: 13, yielded: 14, dropped_states: 31, late_saves: 34, late_restores: 35,
    };
    let last = TierReport { tier: Tier::Host, restore_ms: 15.5, restore_bytes: 16, restore_rows: 17, save_ms: 18.5, save_bytes: 19 };
    let f = TierFacts { rates: Rates { to_host: 20, to_device: 21, prefill_rows: 22 }, bytes_per_row: 23, bytes_per_state: 24, ring_bytes: 25, last };
    let stats = PrefixStats { slots: 26, last_lcp: 27, tile: 32, ahead_rows: 33, host: Some(HostStats::new(&c, &f)), files: Some(FileStats { saved: 28, saved_bytes: 29, skipped: 30 }), ..Default::default() };
    let back = PrefixStats::of_words(stats.words());
    assert_eq!(back, stats);
    assert_eq!(back.host.unwrap().get(), (c, f));
    assert_eq!(back.tier(), Some(last));
    let read = HostStats::new(&c, &TierFacts { last: TierReport::default(), ..f });
    assert!(read != HostStats::new(&c, &f) && read.with_last(back.host) == HostStats::new(&c, &f) && read.with_last(None) == read);
    let none = PrefixStats { slots: 26, ..Default::default() };
    assert_eq!(PrefixStats::of_words(none.words()), none);
}

/// A request that may not go on from rows read ahead ([`Reuse::Asked`]) finds the held prompt as the
/// last request left it.
#[test]
fn rows_read_ahead_can_be_forgotten() {
    let chat = prompt(5_000, 1);
    for (shared, slots) in [(4_990, 4), (4_990, 2), (4_608, 4), (3_000, 4)] {
        let opening = [&chat[..shared], &prompt(3_000, 2)[..]].concat();
        let next = [&opening[..], &prompt(200, 3)].concat();
        let ran = || {
            let mut c = cache(slots);
            run(&mut c, &chat, &[], true);
            let had = c.peek(&next, &[], true, false).resume;
            c.drop_ahead();
            assert_eq!(c.held().0, &chat[..], "nothing was read ahead");
            c.plan(&opening, &[], Reuse::Ahead, false);
            c.tiles_done(&opening, &[], opening.len() as u64 / T);
            c.prefill_end(&opening, &[], opening.len() as u64);
            c.request_end(true, opening.len() as u64);
            (c, had)
        };
        let (mut c, had) = ran();
        assert!(c.peek(&next, &[], true, false).resume > had);
        let asked = { let a = c.asked(); (a.0.to_vec(), a.2) };
        c.drop_ahead();
        assert_eq!((c.held().0, c.held_slots(), c.asked_rows()), (&asked.0[..], asked.1, u64::MAX));
        let plan = c.plan(&next, &[], Reuse::Asked, false);
        assert!(plan.resume <= shared as u64 && plan.stops == 0, "{shared}: {}", plan.resume);
        // (the plan drops them itself where nobody did)
        assert_eq!(ran().0.plan(&next, &[], Reuse::Asked, false), plan);
        // (with one slot more than the read needed the chat's last position is still there)
        assert!(plan.resume == had || shared == 4_608, "{shared}: {} instead of {had}", plan.resume);
    }
}

/// A prompt that is read afresh goes on from nothing, and the next turn of its chat goes on from it as
/// from any other. One with `cache_prompt: false` leaves nothing to go on from.
#[test]
fn a_prompt_read_afresh_is_kept_for_the_next_turn() {
    let chat = prompt(5_000, 1);
    let next = [&chat[..], &prompt(200, 3)].concat();
    for held in [false, true] {
        let after = |reuse: Reuse| {
            let mut c = cache(4);
            if held {
                run(&mut c, &chat, &[], true);
            }
            let first = c.plan(&chat, &[], reuse, false);
            c.tiles_done(&chat, &[], chat.len() as u64 / T);
            c.prefill_end(&chat, &[], chat.len() as u64);
            c.request_end(true, chat.len() as u64);
            (first.resume, c.asked_rows(), c.plan(&next, &[], Reuse::Keep, false).resume)
        };
        let (afresh, keep) = (after(Reuse::Afresh), after(Reuse::Keep));
        assert!(held || after(Reuse::Not).2 == 0, "what `cache_prompt: false` read is gone on from");
        assert_eq!((afresh.0, afresh.1), (0, u64::MAX));
        assert_eq!(keep.0 > 0, held);
        assert!(afresh.2 > 4_000 && afresh.2 == keep.2, "{} and {}", afresh.2, keep.2);
    }
}

/// What is read ahead stays for the request it is meant for, and is nothing to copy off the card until
/// one brings it. The counters of requests leave it out.
#[test]
fn rows_read_ahead_are_no_requests_before_one_brings_them() {
    let all = [Reuse::Not, Reuse::Keep, Reuse::Ahead, Reuse::Asked];
    assert_eq!(all.map(|r| Reuse::of_word(r.word())), all.map(Some));
    assert_eq!(all.map(|r| (r.wanted(), r.keeps())), [(false, false), (true, true), (true, false), (true, true)]);
    assert_eq!(Reuse::of_word(4), None);
    assert_eq!(all.map(Reuse::afresh), [Reuse::Not, Reuse::Afresh, Reuse::Ahead, Reuse::Afresh]);
    assert_eq!((Reuse::Afresh.wanted(), Reuse::of_word(Reuse::Afresh.word())), (false, None));
    assert_eq!([true, false].map(|ok| Reuse::Ahead.only_if(ok)), [Reuse::Ahead, Reuse::Not]);
    let chat = prompt(5_000, 1);
    // (the template sends the end of the last prompt back in another form)
    let opening = [&chat[..4_990], &prompt(3_000, 2)[..]].concat();
    let next = [&opening[..], &prompt(200, 3)].concat();
    for (read, slots) in [(7_990u64, 4), (6_144, 4), (5_120, 4), (4_700, 4), (7_990, 2), (6_144, 2)] {
        let mut c = cache(slots);
        // (whole tiles, but at the end)
        let there = if read == 7_990 { read } else { read / T * T };
        assert_eq!(run(&mut c, &chat, &[], true).stops, 0);
        let (before, asked) = (c.stats(), [c.open(), c.asked()].map(|a| (a.0.to_vec(), a.2)));
        assert_eq!(asked[0], asked[1]);
        let plan = c.plan(&opening, &[], Reuse::Ahead, false);
        assert_eq!((plan.resume, plan.stops, c.reads_ahead()), (9 * 512, AHEAD_BLOCK, true));
        // (a request came when `read` rows were there)
        c.tiles_done(&opening, &[], read / T);
        if read == 7_990 {
            c.prefill_end(&opening, &[], read);
        }
        c.request_end(true, read);
        let now = c.stats();
        assert_eq!((now.requests, now.hits, now.reused_rows, now.ahead_rows), (before.requests, before.hits, before.reused_rows, there - 9 * 512));
        for (tokens, _, slots) in [c.open(), c.asked()] {
            assert_eq!(tokens, &chat[..4_990.min(tokens.len())], "{read}");
            assert!(tokens.len() >= 9 * 512 && slots.iter().all(|s| s.0 <= 9), "{read}: {slots:?}");
            // (the chat's last position stays)
            assert!(tokens.len() == 9 * 512 || slots.iter().any(|s| s.0 == 9), "{read}: {slots:?}");
        }
        // read again up to the end, from the last position in front of the last row there, then the request
        let last = c.held_slots().iter().map(|k| k.0 * T).filter(|&k| k < there).max().or(Some(0));
        let plan = c.plan(&opening, &[], Reuse::Ahead, false);
        assert_eq!(Some(plan.resume), last, "{read}");
        assert!(there < 7_990 || plan.resume == 15 * T);
        c.tiles_done(&opening, &[], 7_990 / T);
        c.prefill_end(&opening, &[], 7_990);
        c.request_end(true, 7_990);
        let plan = run(&mut c, &next, &[], true);
        assert_eq!((plan.resume, plan.stops, c.reads_ahead()), (15 * 512, 0, false));
        assert_eq!((c.open().0, c.asked().0), (&next[..], &next[..]));
        assert_eq!(c.stats().requests, before.requests + 1);
    }
}

/// A request that would write over positions still to be saved takes the free slots first, and of the
/// others only its last position and as many as are saved quickly.
#[test]
fn a_plan_spares_the_slots_that_are_needed_still() {
    let (old, new) = (vec![3; 20_000], vec![4; 9_000]);
    for (needed, more, kept) in [(0..0, 0, 4), (0..4, 0, 1), (0..4, 2, 3), (0..4, 9, 4), (0..3, 0, 1), (1..3, 0, 2)] {
        let mut t = PrefixCache::new(64, 4, 1, true, 0);
        t.plan(&old, &[], true, false);
        t.tiles_done(&old, &[], old.len() as u64 / 64);
        t.request_end(true, old.len() as u64);
        let mut plan = t.plan(&new, &[], true, false);
        let whole = plan.captures.clone();
        assert_eq!(whole.len(), 4);
        t.spare_slots(&mut plan, |slot| needed.contains(&slot), more);
        assert_eq!(plan.captures.len(), kept, "{needed:?} {more}");
        assert_eq!(plan.captures.iter().map(|c| c.0).max(), whole.iter().map(|c| c.0).max());
        assert!(plan.captures.iter().all(|c| plan.captures.iter().filter(|d| d.1 == c.1).count() == 1));
        t.tiles_done(&new, &[], new.len() as u64 / 64);
        t.request_end(true, new.len() as u64);
        assert_eq!(t.held_boundaries().len(), kept, "only the ones it wrote");
    }
}

#[test]
fn the_position_at_an_images_end_is_kept_and_never_costs_the_one_nearest_the_end() {
    let im = |start, len| ImageId { start, len, rows: 1, cols: len, pixels: [1, 1] };
    // an image that ends in the first tile has no position, one that ends on a tile has it there
    for (len, first) in [(53, None), (54, Some(1)), (55, Some(1)), (118, Some(2))] {
        let mut t = PrefixCache::new(64, 8, 1, true, 0).keep_behind_images();
        let plan = t.plan(&vec![3; 9_000], &[im(10, len)], true, false);
        assert_eq!(plan.captures.iter().map(|c| c.0).min().filter(|&k| k < 5), first, "{len}");
    }
    let prompt = vec![3; 20_000];
    let images = [im(100, 1_000)];
    for slots in 1..=8 {
        let tiles = |t: PrefixCache| {
            let mut t = t;
            t.plan(&prompt, &images, true, false).captures.iter().map(|c| c.0).collect::<Vec<_>>()
        };
        let plain = tiles(PrefixCache::new(64, slots, 1, true, 0));
        let mut want = plain.clone();
        want.insert(1, 17);
        want.truncate(slots as usize);
        assert!(!plain.contains(&17));
        assert_eq!(tiles(PrefixCache::new(64, slots, 1, true, 0).keep_behind_images()), want);
    }
    // later turns of the chat keep it while their own positions come and go
    let mut t = PrefixCache::new(64, 8, 1, true, 0).keep_behind_images();
    for turn in 1..30 {
        let prompt = vec![3; 20_000 + 700 * turn];
        let plan = t.plan(&prompt, &images, true, false);
        assert!(turn == 1 || plan.resume > 1_100 && plan.captures.iter().all(|c| c.0 != 17));
        t.tiles_done(&prompt, &images, prompt.len() as u64 / 64);
        t.prefill_end(&prompt, &images, prompt.len() as u64);
        t.request_end(true, prompt.len() as u64);
        assert!(t.held_boundaries().contains(&(17 * 64)), "turn {turn}");
    }
}

/// Positions well behind the prompt's end fall on multiples of the wide block, those nearest it
/// stay, and a growing chat goes on from its last position as before.
#[test]
fn positions_far_behind_the_end_fall_on_whole_wide_blocks() {
    for wide in [1, 2, 4, 8] {
        for anchor in 0..200 {
            assert_eq!(wide_position(anchor, anchor, wide), anchor);
            for k in 0..anchor {
                let at = wide_position(k, anchor, wide);
                assert!(at <= k && k - at < wide && at <= wide_position(k + 1, anchor, wide));
                assert!(if anchor - k < wide.div_ceil(2) { at == k } else { at % wide == 0 });
            }
        }
    }
    let table = |wide| PrefixCache::new(64, 8, 1, true, 0).wide_blocks(wide);
    let at = |wide, n: usize| table(wide).plan(&vec![3; n], &[], true, false).captures.iter().map(|c| c.0).collect::<Vec<_>>();
    assert_eq!(at(1, 1_280), [19, 18, 16, 12, 4]);
    // (12 moves to 8, and 4 to row 0, which is no position)
    assert_eq!(at(8, 1_280), [19, 18, 16, 8]);
    assert_eq!(at(8, 29_538), [461, 460, 458, 448, 440, 424, 392, 328]);
    let mut t = table(8);
    for turn in 1..40 {
        let prompt = vec![3; 5_000 + 330 * turn];
        let plan = t.plan(&prompt, &[], true, false);
        let last = pc_anchor_tiles(prompt.len() as u64 - 330, 64) * 64;
        assert_eq!(plan.resume, if turn == 1 { 0 } else { last }, "turn {turn}");
        t.tiles_done(&prompt, &[], prompt.len() as u64 / 64);
        t.prefill_end(&prompt, &[], prompt.len() as u64);
        t.request_end(true, prompt.len() as u64);
    }
}

/// A lane fork adopts the copied rows and plans with the rows the
/// prompt shares with the source lane's whole held prompt: the request resumes at the copied
/// rows. Shared rows taken against the copied rows alone end where they do, and the resume
/// rule (a shared row past the resume point) then resumes nowhere.
#[test]
fn a_fork_resumes_at_the_copied_rows_with_the_whole_source_prompt_shared() {
    let src = prompt(3000, 9);
    let (tiles, rows) = (5u64, 5 * T);
    let fork = |shared: (u64, u64)| {
        let mut c = cache(4);
        assert!(c.adopt_restored(&src[..rows as usize], &[], tiles, 0).is_some());
        c.restore_done(tiles);
        c.plan_from(&src, &[], true, false, Some(shared)).resume
    };
    assert_eq!(fork(shared_rows(&src, &[], &src, &[])), rows);
    assert_eq!(fork(shared_rows(&src, &[], &src[..rows as usize], &[])), 0);
}

/// A file broke off while its rows were written over those on the card: the request goes on from the
/// row it would have without the file, also from one host memory brought back just before, and no
/// position of the prompt before is left past what both share.
#[test]
fn a_file_that_breaks_off_costs_no_row_the_card_holds() {
    let new = prompt(6000, 9);
    for shared in [0, 700, 2 * T as usize, 2 * T as usize + 1, 2600, 3000] {
        let old = [&new[..shared], &prompt(3000 - shared, 77)].concat();
        let mut c = cache(8);
        run(&mut c, &old, &[], true);
        let own = c.peek(&new, &[], true, false).resume;
        // (positions are kept behind 2, 4 and 5 tiles)
        assert_eq!(own > 0, shared as u64 > 2 * T, "{shared}");
        c.rows_of(&new, &[]);
        assert_eq!(c.held().0, &new[..shared], "{shared}");
        assert_eq!(c.peek(&old, &[], true, false).resume, own, "{shared}");
        let plan = c.plan(&new, &[], true, false);
        assert_eq!((plan.resume, plan.lcp), (own, shared as u64), "{shared}");
    }
    let mut c = cache(4);
    assert!(c.adopt_restored(&new[..2 * T as usize], &[], 2, 0).is_some());
    c.restore_done(2);
    c.rows_of(&new, &[]);
    assert_eq!(c.plan_from(&new, &[], true, false, Some((2 * T + 1, 2 * T + 1))).resume, 2 * T);
}

#[test]
fn a_first_request_is_cold_and_keeps_a_ladder_behind_its_prompt_end() {
    let mut c = cache(8);
    let p = prompt(8 * 512 + 100, 0);
    let plan = run(&mut c, &p, &[], true);
    assert_eq!(plan.resume, 0);
    assert_eq!(plan.resume_slot, None);
    // anchor: the last tile end the guard leaves (8 tiles), then 1, 3 and 7 tiles back
    assert_eq!(c.held_boundaries(), vec![512, 2560, 3584, 4096]);
    assert!(plan.captures.iter().all(|&(k, _)| k * T < p.len() as u64));
}

/// Cancels a request for `p` after `tiles` tiles, with the state there kept or not.
fn cancel(c: &mut PrefixCache, p: &[i32], tiles: u64, keep: bool) -> Option<usize> {
    c.plan(p, &[], true, false);
    c.tiles_done(p, &[], tiles);
    c.prefill_end(p, &[], tiles * T);
    let slot = if keep { c.keep_stop(p, &[]) } else { None };
    if slot.is_some() {
        c.tiles_done(p, &[], tiles);
    }
    c.request_end(true, tiles * T);
    slot
}

#[test]
fn a_cancelled_prefill_goes_on_from_its_last_tile() {
    let p = prompt(400 * 512 + 100, 0);
    // the ladder of a long prompt starts near its end: a cancel before it leaves nothing
    let mut c = cache(6);
    cancel(&mut c, &p, 200, false);
    assert!(c.held_boundaries().is_empty());
    assert_eq!(c.peek(&p, &[], true, false).resume, 0);
    // with the state at the last tile kept, the same prompt, and any that starts like it,
    // goes on from there
    let mut c = cache(6);
    assert!(cancel(&mut c, &p, 200, true).is_some());
    assert_eq!(c.held_boundaries(), [200 * T]);
    assert_eq!(c.peek(&p, &[], true, false).resume, 200 * T);
    let plan = run(&mut c, &p, &[], true);
    assert_eq!(plan.resume, 200 * T);
    // and the request that went on keeps its own positions near the end
    assert_eq!(*c.held_boundaries().last().unwrap(), 400 * T);
    // a prompt that leaves it before that tile cannot use it
    let mut c = cache(6);
    cancel(&mut c, &p, 200, true);
    let mut q = p.clone();
    q[199 * 512] ^= 1;
    assert_eq!(c.peek(&q, &[], true, false).resume, 0);
}

#[test]
fn a_cancel_takes_the_slot_worth_least() {
    // one slot: the position of the request before gives way
    let p = prompt(20 * 512, 0);
    let mut c = cache(1);
    run(&mut c, &p, &[], true);
    assert_eq!(c.held_boundaries(), [19 * T]);
    let q = prompt(20 * 512, 5);
    assert!(cancel(&mut c, &q, 7, true).is_some());
    assert_eq!(c.held_boundaries(), [7 * T]);
    // cancelled again at the same tile: the only slot was promised to a later position of
    // this request, and is given back
    assert!(cancel(&mut c, &q, 7, true).is_some());
    assert_eq!(c.held_boundaries(), [7 * T]);
    // a full table: the furthest back of the ladder goes, the positions near the end stay
    let mut c = cache(3);
    run(&mut c, &p, &[], true);
    assert_eq!(c.held_boundaries(), [16 * T, 18 * T, 19 * T]);
    let mut longer = p.clone();
    longer.extend(prompt(300 * 512, 8));
    assert!(cancel(&mut c, &longer, 100, true).is_some());
    assert_eq!(*c.held_boundaries().last().unwrap(), 100 * T);
    assert_eq!(c.peek(&longer, &[], true, false).resume, 100 * T);
    // no whole tile, nothing in, or no reuse: nothing to keep
    let mut c = cache(3);
    assert_eq!(c.keep_stop(&p, &[]), None);
    c.plan(&p, &[], true, false);
    c.prefill_end(&p, &[], 3 * T + 8);
    assert_eq!(c.keep_stop(&p, &[]), None);
    assert_eq!(PrefixCache::off().keep_stop(&p, &[]), None);
}

/// The rows of a cancelled prompt stay for the next request and leave the card only behind one that had
/// scores: the ones before them that some request had vouched for may go at any time.
#[test]
fn rows_nobody_saw_scores_of_do_not_leave_the_card() {
    let (p, longer) = (prompt(20 * 512, 0), prompt(400 * 512 + 100, 0));
    let gone = |c: &PrefixCache| (c.open().0.len() as u64, c.asked().0.len() as u64);
    let mut c = cache(6);
    cancel(&mut c, &longer, 200, true);
    assert!(!c.doubt() && c.open().0.len() as u64 > 199 * T);
    c.unscored();
    assert!(c.doubt() && gone(&c) == (0, 0) && c.open().2.is_empty());
    assert_eq!(c.peek(&longer, &[], true, false).resume, 200 * T);
    // cancelled again further on, and read to its end by a request that had a token
    cancel(&mut c, &longer, 300, true);
    c.unscored();
    assert_eq!(gone(&c), (0, 0));
    run(&mut c, &longer, &[], true);
    assert_eq!(gone(&c), (longer.len() as u64, longer.len() as u64));
    // behind rows a request had scores of, only those stay sound
    let mut c = cache(6);
    run(&mut c, &p, &[], true);
    cancel(&mut c, &longer, 100, true);
    c.unscored();
    assert_eq!(gone(&c), (19 * T + 1, 19 * T + 1));
    assert_eq!(c.open().2.iter().map(|s| s.0).max(), Some(19));
    // the rows of another place vouch for nothing
    let mut c = cache(6);
    run(&mut c, &p, &[], true);
    c.plan(&longer, &[], true, false);
    c.vouch_at_most(0);
    c.unscored();
    assert_eq!(gone(&c), (0, 0));
    // a saved prompt comes back sound, but for rows of the card it is not copied over
    for (unsound, left) in [(true, 0), (false, 20 * T)] {
        let mut c = cache(6);
        run(&mut c, &p, &[], true);
        if unsound {
            c.plan(&p, &[], false, false);
            c.tiles_done(&p, &[], 10);
            c.prefill_end(&p, &[], 10 * T);
            c.request_end(true, 10 * T);
            c.unscored();
            assert!(c.held().0.len() as u64 == 10 * T && gone(&c) == (0, 0));
        }
        c.adopt_restored(&p, &[], 19, 0);
        c.restore_done(19);
        assert_eq!(c.asked().0.len() as u64, left);
    }
}

/// A request that goes on from a kept position and is cancelled before its first tile ends
/// leaves that position as it found it.
#[test]
fn a_cancel_right_after_a_resume_loses_nothing() {
    let p = prompt(400 * 512 + 100, 0);
    let mut c = cache(6);
    cancel(&mut c, &p, 200, true);
    for _ in 0..3 {
        assert_eq!(c.plan(&p, &[], true, false).resume, 200 * T);
        c.prefill_end(&p, &[], 200 * T);
        assert_eq!(c.keep_stop(&p, &[]), None);
        c.request_end(true, 200 * T);
    }
    assert_eq!(c.held_boundaries(), [200 * T]);
    // the same picture behind the position does not stop it, another one does (the rule
    // wants the row behind the position to be the same)
    let img = |px| ImageId { start: 200 * T, len: 64, rows: 8, cols: 8, pixels: [px, 0] };
    let mut c = cache(6);
    c.plan(&p, &[img(1)], true, false);
    c.tiles_done(&p, &[img(1)], 200);
    c.prefill_end(&p, &[img(1)], 200 * T);
    assert!(c.keep_stop(&p, &[img(1)]).is_some());
    c.tiles_done(&p, &[img(1)], 200);
    c.request_end(true, 200 * T);
    assert_eq!(c.peek(&p, &[img(1)], true, false).resume, 200 * T);
    assert_eq!(c.peek(&p, &[img(2)], true, false).resume, 0);
}

#[test]
fn an_appended_turn_resumes_at_the_last_kept_position() {
    let mut c = cache(8);
    let p1 = prompt(3000, 0);
    run(&mut c, &p1, &[], true);
    // the next turn drops the last few rows of the old prompt and appends
    let mut p2 = p1[..2990].to_vec();
    p2.extend(prompt(700, 7));
    let plan = run(&mut c, &p2, &[], true);
    assert_eq!(plan.lcp, 2990);
    assert_eq!(plan.resume, 2560);
    assert!(plan.resume < plan.cap);
    assert_eq!(c.stats().last_reused_rows, 2560);
    assert_eq!(c.stats().hits, 1);
    // the new prompt's own anchor is kept too
    assert!(c.held_boundaries().contains(&3584));
}

#[test]
fn the_same_prompt_again_still_prefills_its_last_rows() {
    let mut c = cache(4);
    let p = prompt(2048, 3);
    run(&mut c, &p, &[], true);
    let plan = run(&mut c, &p, &[], true);
    // never the prompt end, never past the guard
    assert_eq!(plan.resume, 1536);
    assert!(plan.resume < p.len() as u64);
}

#[test]
fn a_prompt_that_differs_early_drops_the_positions_behind_the_difference() {
    let mut c = cache(8);
    let p1 = prompt(6000, 0);
    run(&mut c, &p1, &[], true);
    assert!(c.held_boundaries().contains(&5632));
    let mut p2 = p1[..1500].to_vec();
    p2.extend(prompt(3000, 9));
    let plan = c.plan(&p2, &[], true, false);
    assert_eq!(plan.cap, 1500);
    // 5632 - 7 * 512 = 2048 is past the difference; nothing is held below it
    assert_eq!(plan.resume, 0);
    assert!(c.held_boundaries().iter().all(|&b| b <= 1500));
}

#[test]
fn a_cold_request_does_not_resume_but_keeps_what_it_shares() {
    let mut c = cache(8);
    let p = prompt(3000, 0);
    run(&mut c, &p, &[], true);
    let before = c.held_boundaries();
    let plan = run(&mut c, &p, &[], false);
    assert_eq!(plan.resume, 0);
    assert_eq!(c.held_boundaries(), before);
    assert_eq!(c.stats().hits, 0);
}

#[test]
fn zeroed_rows_and_failed_requests_forget_everything() {
    let mut c = cache(8);
    let p = prompt(3000, 0);
    run(&mut c, &p, &[], true);
    let plan = c.plan(&p, &[], true, true);
    assert_eq!(plan.resume, 0);
    c.tiles_done(&p, &[], 5);
    c.prefill_end(&p, &[], 3000);
    c.request_end(false, 3600);
    assert!(c.held_boundaries().is_empty());
    assert_eq!(c.plan(&p, &[], true, false).resume, 0);
}

#[test]
fn a_cancelled_prefill_keeps_only_the_positions_its_finished_tiles_wrote() {
    let mut c = cache(8);
    let p = prompt(10 * 512 + 50, 0);
    let plan = c.plan(&p, &[], true, false);
    assert!(plan.captures.len() >= 3);
    // cancelled after 4 whole tiles
    c.tiles_done(&p, &[], 4);
    c.prefill_end(&p, &[], 4 * 512);
    c.request_end(true, 4 * 512 + 600);
    assert!(c.held_boundaries().iter().all(|&b| b <= 4 * 512));
    assert_eq!(c.stats().held_rows, 4 * 512);
    // the same prompt again resumes from what was finished
    let again = c.plan(&p, &[], true, false);
    assert!(again.resume > 0 && again.resume <= 4 * 512);
}

#[test]
fn another_picture_at_the_same_place_stops_reuse_before_it() {
    let mut c = cache(8);
    let p = prompt(4000, 0);
    let img = |px: u64| ImageId {
        start: 1100,
        len: 256,
        rows: 16,
        cols: 16,
        pixels: [px, 1],
    };
    run(&mut c, &p, &[img(1)], true);
    // same tokens, same picture: reuse past the image
    let same = c.plan(&p, &[img(1)], true, false);
    assert_eq!(same.cap, 4000);
    assert!(same.resume > 1100 + 256);
    c.tiles_done(&p, &[img(1)], 7);
    c.prefill_end(&p, &[img(1)], 4000);
    c.request_end(true, 4600);
    // same tokens, another picture: reuse stops before its run
    let other = c.plan(&p, &[img(2)], true, false);
    assert_eq!(other.lcp, 4000);
    assert_eq!(other.cap, 1100);
    assert!(other.resume <= 1100);
    // a prompt that lost the picture (text there instead) cannot pass its start either
    let mut c2 = cache(8);
    run(&mut c2, &p, &[img(1)], true);
    assert_eq!(c2.plan(&p, &[], true, false).cap, 1100);
}

#[test]
fn slots_go_to_free_places_first_and_then_to_the_least_valuable_position() {
    let mut c = cache(2);
    let p1 = prompt(5 * 512 + 100, 0);
    run(&mut c, &p1, &[], true);
    // two slots: the anchor (5 tiles) and one tile behind it
    assert_eq!(c.held_boundaries(), vec![2048, 2560]);
    // an appended turn resumes at 2560 and keeps its own anchor in the other slot
    let mut p2 = p1.clone();
    p2.extend(prompt(1500, 5));
    let plan = run(&mut c, &p2, &[], true);
    assert_eq!(plan.resume, 2560);
    assert_eq!(c.held_boundaries(), vec![2560, 4096]);
}

#[test]
fn one_slot_moves_forward_but_never_in_the_tile_that_reads_it() {
    let mut c = cache(1);
    let p1 = prompt(2 * 512 + 100, 0);
    run(&mut c, &p1, &[], true);
    assert_eq!(c.held_boundaries(), vec![1024]);
    // one tile further: the tile that would write the slot is the one that reads it
    let mut p2 = p1.clone();
    p2.extend(prompt(512, 5));
    let plan = run(&mut c, &p2, &[], true);
    assert_eq!(plan.resume, 1024);
    assert!(plan.captures.is_empty());
    assert_eq!(c.held_boundaries(), vec![1024]);
    // two tiles further: a later tile writes it
    let mut p3 = p2.clone();
    p3.extend(prompt(1024, 6));
    let plan = run(&mut c, &p3, &[], true);
    assert_eq!(plan.resume, 1024);
    assert_eq!(plan.captures.len(), 1);
    assert_eq!(c.held_boundaries(), vec![2560]);
}

#[test]
fn the_ring_bound_follows_what_a_request_overwrote() {
    // a ring of 8960 rows (window 8192)
    let mut c = PrefixCache::new(T, 8, 1, true, 8960);
    let p1 = prompt(20_000, 0);
    let plan = c.plan(&p1, &[], true, false);
    assert_eq!(plan.ring_flo, 0);
    c.tiles_done(&p1, &[], 39);
    c.prefill_end(&p1, &[], 20_000);
    // 3000 generated tokens: rows up to 23_000 + slack were written
    c.request_end(true, 23_512);
    // an appended turn: everything below 23_512 - 8960 was overwritten
    let mut p2 = p1.clone();
    p2.extend(prompt(400, 4));
    let plan = c.plan(&p2, &[], true, false);
    assert!(plan.resume > 0);
    assert_eq!(plan.ring_flo, 23_512 - 8960);
    // a cold request reads from 0 again: its prefill writes every row
    let cold = c.plan(&prompt(9000, 8), &[], true, false);
    assert_eq!((cold.resume, cold.ring_flo), (0, 0));
}

#[test]
fn pixel_digests_tell_pictures_and_grids_apart() {
    let a: Vec<u16> = (0..4096u32).map(|i| (i * 7) as u16).collect();
    let mut b = a.clone();
    b[4095] ^= 1;
    assert_eq!(pixel_digest(&a, (2, 2)), pixel_digest(&a, (2, 2)));
    assert_ne!(pixel_digest(&a, (2, 2)), pixel_digest(&b, (2, 2)));
    assert_ne!(pixel_digest(&a, (2, 2)), pixel_digest(&a, (1, 4)));
    assert_ne!(pixel_digest(&a[..4093], (2, 2)), pixel_digest(&a[..4094], (2, 2)));
}

#[test]
fn a_table_keeps_the_slots_that_could_be_prepared() {
    let mut t = PrefixCache::new(512, 4, 100, true, 0);
    t.keep_first(2);
    assert_eq!((t.slot_count(), t.stats().slots, t.enabled()), (2, 2, true));
    let ids: Vec<i32> = (0..9000).collect();
    assert!(t.plan(&ids, &[], true, true).captures.iter().all(|&(_, slot)| slot < 2));
    t.keep_first(0);
    assert_eq!((t.slot_count(), t.stats().slots, t.enabled()), (0, 0, false));
}

#[test]
fn today_s_tuning_values() {
    // Pin the current values here because the guard and the ladder may change with measurements
    assert_eq!(crate::decisions::pc_tail_guard(), 8);
    assert_eq!(pc_anchor_tiles(8 * 512 + 100, 512), 8);
    assert_eq!(pc_anchor_tiles(8 * 512 + 9, 512), 8);
    assert_eq!(pc_anchor_tiles(8 * 512 + 8, 512), 7);
    let back: Vec<u64> = (0..5).map(crate::decisions::pc_ladder_back).collect();
    assert_eq!(back, vec![0, 1, 3, 7, 15]);
    assert_eq!(DEFAULT_SLOTS, 8);
    // which kept position: a readable slot at a position the rule allows, the furthest
    assert!(pc_resume_pick(true, true, 1024, 512) && pc_resume_pick(true, true, 512, 0));
    assert!(!pc_resume_pick(true, true, 512, 512) && !pc_resume_pick(true, true, 512, 1024));
    assert!(!pc_resume_pick(false, true, 1024, 512) && !pc_resume_pick(true, false, 1024, 512));
    // the table is forgotten after zeroed rows and on an engine that cannot resume
    assert!(pc_table_void(true, true) && pc_table_void(false, false));
    assert!(!pc_table_void(false, true));
    // the tile at the resume point reads the resume slot, and no other
    assert!(pc_reads_resume_slot(3, 3, 1536));
    assert!(!pc_reads_resume_slot(4, 3, 1536) && !pc_reads_resume_slot(0, 0, 0));
    // the ring's first valid position is tracked only on an engine that has a ring
    assert_eq!(crate::decisions::pc_ring_after(100, 512, 9000, 8960), 100);
    assert_eq!(crate::decisions::pc_ring_after(100, 512, 9500, 8960), 540);
    assert_eq!(crate::decisions::pc_ring_after(100, 512, 9500, 0), 100);
}

#[test]
fn bypass_requests_schedule_no_captures_or_stop_slots_while_ahead_and_afresh_keep() {
    let chat = prompt(2093, 1);
    let comp = prompt(1280, 2);

    // Fresh table + Reuse::Not: zero captures on completion and zero stop captures on cancel.
    for p in [&chat, &comp] {
        let mut c = cache(3);
        let plan = c.plan(p, &[], Reuse::Not, false);
        assert_eq!(plan.resume, 0);
        assert!(plan.captures.is_empty(), "fresh bypass must schedule no disposable captures");
        assert!(!c.may_keep());
        c.tiles_done(p, &[], p.len() as u64 / T);
        c.prefill_end(p, &[], p.len() as u64);
        c.request_end(true, p.len() as u64);
        assert!(c.held_boundaries().is_empty());
        assert!(c.may_keep());

        // Cancel on an aligned boundary: keep_stop must return None for Reuse::Not.
        let plan = c.plan(p, &[], Reuse::Not, false);
        assert!(plan.captures.is_empty());
        c.tiles_done(p, &[], 1);
        c.prefill_end(p, &[], T);
        assert_eq!(c.keep_stop(p, &[]), None, "bypass cancel must not allocate a stop slot");
        c.request_end(true, T);
        assert!(c.held_boundaries().is_empty());
    }

    // Warm table + Reuse::Not: no new captures, no stop slots, and existing retained slots stay intact.
    let mut c = cache(3);
    run(&mut c, &chat, &[], true);
    let held = c.held_boundaries();
    assert_eq!(held, vec![512, 1536, 2048]);
    let same_bypass = run(&mut c, &chat, &[], false);
    assert_eq!((same_bypass.resume, same_bypass.captures.len()), (0, 0));
    assert_eq!(c.held_boundaries(), held);

    let longer = [&chat[..], &prompt(1500, 9)[..]].concat();
    let longer_bypass = run(&mut c, &longer, &[], false);
    assert_eq!((longer_bypass.resume, longer_bypass.captures.len()), (0, 0));
    assert_eq!(c.held_boundaries(), held, "bypass extending past held prompt must not evict existing slots");

    let other = prompt(2093, 99);
    let other_bypass = c.plan(&other, &[], Reuse::Not, false);
    assert_eq!((other_bypass.resume, other_bypass.captures.len()), (0, 0));
    c.tiles_done(&other, &[], 1);
    c.prefill_end(&other, &[], T);
    assert_eq!(c.keep_stop(&other, &[]), None);
    c.request_end(true, T);
    assert!(c.held_boundaries().is_empty());

    // Warm bypass cancelled at an already-held authorized boundary (512 < open): preserves the
    // lookahead token without allocating a new slot so a normal retry still resumes at 512.
    let mut c = cache(3);
    run(&mut c, &chat, &[], true);
    let warm_cancel = c.plan(&chat, &[], Reuse::Not, false);
    assert_eq!((warm_cancel.resume, warm_cancel.captures.len()), (0, 0));
    c.tiles_done(&chat, &[], 1);
    c.prefill_end(&chat, &[], T);
    assert_eq!(c.keep_stop(&chat, &[]), None, "warm bypass cancel must not allocate a slot");
    c.request_end(true, T);
    assert_eq!(c.held().0.len() as u64, T + 1, "authorized lookahead row must be preserved");
    assert_eq!(c.plan(&chat, &[], Reuse::Keep, false).resume, T);
    c.request_end(true, T);

    // Warm bypass diverging AT row 512 (open == 512): row 512 is unauthorized, so cancel at 512
    // must not extend lookahead or allow reuse.
    let mut c = cache(3);
    run(&mut c, &chat, &[], true);
    let div = [&chat[..T as usize], &prompt(1581, 77)[..]].concat();
    let div_bypass = c.plan(&div, &[], Reuse::Not, false);
    assert_eq!((div_bypass.resume, div_bypass.captures.len()), (0, 0));
    c.tiles_done(&div, &[], 1);
    c.prefill_end(&div, &[], T);
    assert_eq!(c.keep_stop(&div, &[]), None);
    c.request_end(true, T);
    assert_eq!(c.held().0.len() as u64, T);
    assert_eq!(c.peek(&chat, &[], true, false).resume, 0);
    assert_eq!(c.peek(&div, &[], true, false).resume, 0);

    // Reset (rows_zeroed = true) must not clear the running bypass or ahead flag.
    let mut c = cache(3);
    run(&mut c, &chat, &[], true);
    let reset_bypass = c.plan(&chat, &[], Reuse::Not, true);
    assert_eq!((reset_bypass.resume, reset_bypass.captures.len()), (0, 0));
    assert!(!c.may_keep(), "rows_zeroed reset must preserve bypass flag");
    c.tiles_done(&chat, &[], 1);
    c.prefill_end(&chat, &[], T);
    assert_eq!(c.keep_stop(&chat, &[]), None, "reset bypass cancel must not allocate a stop slot");
    c.request_end(true, T);
    assert!(c.held_boundaries().is_empty());
    assert!(c.may_keep());

    let mut c = cache(3);
    run(&mut c, &chat, &[], true);
    let reset_ahead = c.plan(&chat, &[], Reuse::Ahead, true);
    assert!(c.reads_ahead() && c.may_keep() && reset_ahead.stops == AHEAD_BLOCK && !reset_ahead.captures.is_empty());

    // Reuse::Ahead and Reuse::Afresh retain capture and keep_stop semantics unchanged.
    for reuse in [Reuse::Ahead, Reuse::Afresh] {
        let mut c = cache(3);
        let plan = c.plan(&chat, &[], reuse, false);
        assert_eq!(plan.resume, 0);
        assert!(c.may_keep());
        assert_eq!(plan.captures.len(), 3, "{reuse:?} must still schedule captures");
        // Unplanned boundary 2 * T (1,024) on cancel still allocates a stop slot.
        c.tiles_done(&chat, &[], 2);
        c.prefill_end(&chat, &[], 2 * T);
        assert!(c.keep_stop(&chat, &[]).is_some(), "{reuse:?} must keep unplanned stop boundary");
        c.tiles_done(&chat, &[], 2);
        c.request_end(true, 2 * T);
        assert!(c.held_boundaries().contains(&(2 * T)));
    }
}

#[test]
fn stop_plan_and_keep_stop_with_separate_existing_retention_from_live_copy() {
    let chat = prompt(2093, 1);

    // 1. Fresh bypass: stop_plan is None; neither can_copy=false nor true copies or extends.
    let mut c = cache(3);
    assert_eq!(c.plan(&chat, &[], Reuse::Not, false).captures.len(), 0);
    assert_eq!(c.stop_plan(T), StopPlan::None);
    c.tiles_done(&chat, &[], 1);
    c.prefill_end(&chat, &[], T);
    assert_eq!(c.stop_plan(T), StopPlan::None);
    assert_eq!(c.keep_stop_with(&chat, &[], false), None);
    assert_eq!(c.held().0.len() as u64, T);
    c.request_end(true, T);
    assert!(c.held_boundaries().is_empty());

    // 2. Warm bypass at already-held authorized boundary (512 < open) with can_copy = false
    //    (e.g. staging moved to another lane): stop_plan is RetainExisting before and after
    //    tiles_done+prefill_end, lookahead is preserved with zero slot allocation, and retry
    //    resumes ONLY at 512 (never at uncopied 1,536 or 2,048).
    let mut c = cache(3);
    run(&mut c, &chat, &[], true);
    assert_eq!(c.held_boundaries(), vec![512, 1536, 2048]);
    assert_eq!(c.plan(&chat, &[], Reuse::Not, false).captures.len(), 0);
    assert_eq!(c.stop_plan(T), StopPlan::RetainExisting);
    assert_eq!(c.stop_plan(2 * T), StopPlan::None, "unheld boundary on bypass must be None");
    c.tiles_done(&chat, &[], 1);
    c.prefill_end(&chat, &[], T);
    assert_eq!(c.stop_plan(T), StopPlan::RetainExisting);
    assert_eq!(c.keep_stop_with(&chat, &[], false), None);
    c.request_end(true, T);
    c.unscored();
    assert_eq!(c.held().0.len() as u64, T + 1);
    assert!(c.open().0.is_empty(), "unscored cancelled warm bypass must not export rows");
    assert_eq!(c.peek(&chat, &[], true, false).resume, T);

    // 3. Warm bypass diverging AT 512 (token or image mark): 512 == open, so stop_plan is None
    //    and can_copy = false refuses lookahead retention -> 0 reuse.
    let mut c = cache(3);
    run(&mut c, &chat, &[], true);
    let div = [&chat[..T as usize], &prompt(1581, 77)[..]].concat();
    let _ = c.plan(&div, &[], Reuse::Not, false);
    assert_eq!(c.stop_plan(T), StopPlan::None);
    c.tiles_done(&div, &[], 1);
    c.prefill_end(&div, &[], T);
    assert_eq!(c.keep_stop_with(&div, &[], false), None);
    c.request_end(true, T);
    assert_eq!(c.held().0.len() as u64, T);
    assert_eq!(c.peek(&chat, &[], true, false).resume, 0);
    assert_eq!(c.peek(&div, &[], true, false).resume, 0);

    let img = |px| ImageId { start: T, len: 64, rows: 8, cols: 8, pixels: [px, 0] };
    let mut c = cache(3);
    run(&mut c, &chat, &[img(1)], true);
    let _ = c.plan(&chat, &[img(2)], Reuse::Not, false);
    assert_eq!(c.stop_plan(T), StopPlan::None, "pixel change at boundary must forbid RetainExisting");
    c.tiles_done(&chat, &[img(2)], 1);
    c.prefill_end(&chat, &[img(2)], T);
    assert_eq!(c.keep_stop_with(&chat, &[img(2)], false), None);
    c.request_end(true, T);
    assert_eq!(c.peek(&chat, &[img(1)], true, false).resume, 0);
    assert_eq!(c.peek(&chat, &[img(2)], true, false).resume, 0);

    // 4. Warm bypass cancelled at uncopied/unaligned 256 (below 512) or 768 (below 1,536):
    //    never asserts uncopied rows valid.
    let mut c = cache(3);
    run(&mut c, &chat, &[], true);
    let _ = c.plan(&chat, &[], Reuse::Not, false);
    assert_eq!(c.stop_plan(256), StopPlan::None);
    c.tiles_done(&chat, &[], 0);
    c.prefill_end(&chat, &[], 256);
    assert_eq!(c.keep_stop_with(&chat, &[], false), None);
    c.request_end(true, 256);
    assert_eq!(c.held().0.len(), 256);
    assert_eq!(c.peek(&chat, &[], true, false).resume, 0);

    // 5. Normal Reuse::Keep at unplanned boundary 1,024: stop_plan predicts CopyNew BEFORE
    //    prefill_end (even while planned captures > 1,024 are PcWriting); can_copy = false
    //    allocates nothing and does not extend lookahead past saved rows; can_copy = true
    //    allocates a slot and extends lookahead.
    let mut c = cache(3);
    let plan = c.plan(&chat, &[], Reuse::Keep, false);
    assert_eq!(plan.captures.len(), 3);
    assert_eq!(c.stop_plan(T), StopPlan::RetainExisting, "planned capture at T commits on tiles_done");
    assert_eq!(c.stop_plan(2 * T), StopPlan::CopyNew, "unplanned 2*T with PcWriting>2*T predicts CopyNew");
    c.tiles_done(&chat, &[], 2);
    c.prefill_end(&chat, &[], 2 * T);
    assert_eq!(c.stop_plan(2 * T), StopPlan::CopyNew);
    assert_eq!(c.keep_stop_with(&chat, &[], false), None);
    assert_eq!(c.held().0.len() as u64, 2 * T, "can_copy=false must not extend unheld boundary");
    let slot = c.keep_stop_with(&chat, &[], true).expect("can_copy=true must allocate stop slot");
    c.tiles_done(&chat, &[], 2);
    c.request_end(true, 2 * T);
    assert_eq!(c.held().0.len() as u64, 2 * T + 1);
    assert!(c.held_slots().iter().any(|&(k, s)| k == 2 && s == slot));
    assert_eq!(c.peek(&chat, &[], true, false).resume, 2 * T);

    // 6. Reuse::Afresh / Reuse::Ahead on already-held boundary: stop_plan is RetainExisting
    //    so callers need no live-state copy; unplanned boundary stays CopyNew.
    for reuse in [Reuse::Afresh, Reuse::Ahead] {
        let mut c = cache(3);
        run(&mut c, &chat, &[], true);
        let _ = c.plan(&chat, &[], reuse, false);
        assert_eq!(c.stop_plan(T), StopPlan::RetainExisting);
        assert_eq!(c.stop_plan(2 * T), StopPlan::CopyNew);
    }
}
