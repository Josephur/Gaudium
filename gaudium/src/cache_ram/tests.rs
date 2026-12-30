//! Tests of the host-RAM store of kept prompts.

use super::*;

const MIB: u64 = 1 << 20;
const T: u64 = 512;
/// Bytes of one tile's rows and of one state in these tests (whole huge pages).
const TB: u64 = 4 * MIB;
const SB: u64 = 2 * MIB;
const ENG: EngineId = [1, 2];

fn prompt(n: usize, salt: i32) -> Vec<i32> {
    (0..n as i32).map(|i| i.wrapping_mul(31) ^ salt).collect()
}

/// Saves the first `tiles` tiles of `p` with states after each of `at`, as an engine would:
/// every copy completes.
fn save(c: &mut HostCache, p: &[i32], tiles: u64, at: &[u64]) -> Option<u64> {
    save_of(c, p, tiles, at, TB, SB)
}

/// The same with tiles of `tb` bytes and states of `sb`.
fn save_of(c: &mut HostCache, p: &[i32], tiles: u64, at: &[u64], tb: u64, sb: u64) -> Option<u64> {
    let t = c.open_save(ENG, T, tb, p, &[], tiles, at, 8, sb, 0)?;
    let n = tiles.saturating_sub(t.have_tiles);
    if n > 0 {
        let segs = c.begin_rows(t.entry, n, tb)?;
        for (i, s) in segs.iter().enumerate() {
            // each tile's rows are marked with its index and the prompt's first token
            unsafe { s.write_bytes((t.have_tiles as usize + i) as u8 ^ p[0] as u8, 16) };
        }
        assert_eq!(c.end_rows(t.entry, tiles), tiles);
    }
    for &k in at.iter().rev() {
        if t.have_states.contains(&k) {
            continue;
        }
        let extra = c.is_extra(t.entry, k, tiles);
        let room = if extra { c.begin_extra(t.entry, sb) } else { c.begin_piece(t.entry, sb) };
        let Some(ptr) = room else {
            assert!(extra);
            continue;
        };
        unsafe { ptr.write_bytes(k as u8, 16) };
        assert!(c.end_state(t.entry, k, 1, 1));
    }
    Some(t.entry)
}

#[test]
fn a_saved_prefix_is_found_by_a_prompt_that_shares_it_and_only_inside_what_it_shares() {
    let mut c = HostCache::new(256 * MIB, false);
    let p = prompt(6 * 512 + 100, 0);
    let id = save(&mut c, &p, 6, &[3, 6]).unwrap();
    assert_eq!(c.tiles_of(id), 6);
    // the bytes held are whole segments: 6 tiles and 2 states
    assert_eq!(c.held_bytes(), 6 * TB + 2 * SB);
    // an appended turn resumes at the last kept position
    let mut p2 = p.clone();
    p2.extend(prompt(300, 9));
    let f = c.find(ENG, T, &p2, &[], true, true).unwrap();
    assert_eq!((f.entry, f.pos, f.lcp), (id, 6 * 512, p.len() as u64));
    // a prompt that leaves the saved one inside tile 4 resumes at the position before it
    let mut p3 = p[..4 * 512 + 7].to_vec();
    p3.extend(prompt(900, 5));
    assert_eq!(c.find(ENG, T, &p3, &[], true, true).unwrap().pos, 3 * 512);
    // a prompt that ends at a kept position cannot resume there (its last rows are prefilled)
    assert_eq!(
        c.find(ENG, T, &p[..6 * 512], &[], true, true).unwrap().pos,
        3 * 512
    );
    // nothing shared, a cold request, another engine, another tile width: no entry
    assert!(c.find(ENG, T, &prompt(4000, 77), &[], true, true).is_none());
    assert!(c.find(ENG, T, &p2, &[], false, true).is_none());
    assert!(c.find(ENG, T, &p2, &[], true, false).is_none());
    assert!(c.find([1, 3], T, &p2, &[], true, true).is_none());
    assert!(c.find(ENG, 256, &p2, &[], true, true).is_none());
}

#[test]
fn another_picture_stops_a_restore_before_it() {
    let mut c = HostCache::new(256 * MIB, false);
    let p = prompt(6 * 512 + 100, 0);
    let img = |px: u64| ImageId {
        start: 2 * 512 + 40,
        len: 256,
        rows: 16,
        cols: 16,
        pixels: [px, 1],
    };
    let t = c
        .open_save(ENG, T, TB, &p, &[img(1)], 6, &[2, 6], 8, SB, 0)
        .unwrap();
    c.begin_rows(t.entry, 6, TB).unwrap();
    c.end_rows(t.entry, 6);
    for k in [2u64, 6] {
        c.begin_piece(t.entry, SB).unwrap();
        c.end_state(t.entry, k, 1, 1);
    }
    let mut p2 = p.clone();
    p2.extend(prompt(300, 9));
    // the same picture: resume past it; another one, or none: before its run
    assert_eq!(
        c.find(ENG, T, &p2, &[img(1)], true, true).unwrap().pos,
        6 * 512
    );
    let f = c.find(ENG, T, &p2, &[img(2)], true, true).unwrap();
    assert_eq!((f.pos, f.cap), (2 * 512, 2 * 512 + 40));
    assert_eq!(c.find(ENG, T, &p2, &[], true, true).unwrap().pos, 2 * 512);
}

#[test]
fn a_next_turn_extends_its_entry_and_a_branch_cuts_it() {
    let mut c = HostCache::new(256 * MIB, false);
    let p1 = prompt(4 * 512 + 100, 0);
    let id = save(&mut c, &p1, 4, &[4]).unwrap();
    let before = c.held_bytes();
    // the next turn shares every tile: the same entry grows by the new tiles only
    let mut p2 = p1.clone();
    p2.extend(prompt(1100, 3));
    assert_eq!(save(&mut c, &p2, 6, &[6]), Some(id));
    assert_eq!(c.stats().entries, 1);
    assert_eq!(c.held_bytes(), before + 2 * TB + SB);
    assert_eq!(c.states_of(id), vec![4, 6]);
    // a branch that leaves the prompt inside tile 5 continues it too (it shares 5 of 6
    // tiles): the entry is cut to them and the state past the branch point is dropped
    let mut p3 = p2[..5 * 512 + 9].to_vec();
    p3.extend(prompt(800, 8));
    assert_eq!(save(&mut c, &p3, 6, &[6]), Some(id));
    assert_eq!(c.tiles_of(id), 6);
    assert_eq!(c.states_of(id), vec![4, 6]);
    // the old branch can still resume where the two are the same
    assert_eq!(c.find(ENG, T, &p2, &[], true, true).unwrap().pos, 4 * 512);
}

#[test]
fn another_conversation_gets_an_entry_of_its_own() {
    let mut c = HostCache::new(256 * MIB, false);
    // two conversations with the same first tile (a system prompt)
    let sys = prompt(600, 1);
    let mut a = sys.clone();
    a.extend(prompt(5 * 512, 2));
    let mut b = sys.clone();
    b.extend(prompt(3 * 512, 3));
    let ia = save(&mut c, &a, 5, &[5]).unwrap();
    let ib = save(&mut c, &b, 3, &[3]).unwrap();
    assert_ne!(ia, ib);
    assert_eq!(c.stats().entries, 2);
    // each comes back to its own rows
    assert_eq!(
        c.find(ENG, T, &a, &[], true, true).unwrap(),
        Found {
            entry: ia,
            tiles: 5,
            pos: 5 * 512,
            lcp: a.len() as u64,
            cap: a.len() as u64
        }
    );
    assert_eq!(c.find(ENG, T, &b, &[], true, true).unwrap().entry, ib);
}

#[test]
fn a_full_budget_evicts_the_entry_used_least_recently_and_refuses_what_cannot_fit() {
    // room for 5 tiles and 2 states
    let mut c = HostCache::new(5 * TB + 2 * SB, false);
    let a = save(&mut c, &prompt(2 * 512 + 50, 1), 2, &[2]).unwrap();
    let b = save(&mut c, &prompt(2 * 512 + 50, 2), 2, &[2]).unwrap();
    assert_eq!(c.held_bytes(), 4 * TB + 2 * SB);
    // a is used again, so b is the older one
    let v = c.begin_read(a, 2).unwrap();
    assert_eq!(v.rows.len(), 2);
    c.end_read(a, true);
    // a third conversation needs 2 tiles and a state: b leaves, a stays
    let d = save(&mut c, &prompt(2 * 512 + 50, 3), 2, &[2]).unwrap();
    assert!(c.contains(a) && !c.contains(b) && c.contains(d));
    assert_eq!(c.stats().evictions, 1);
    assert!(c.held_bytes() <= c.budget_bytes());
    // the entry that left gave its segments to the save that needed the room: all three
    // were taken (two tiles, one state), none is left over
    assert_eq!(c.spare_bytes(), 0);
    c.settle();
    // an entry that is cut gives its tail back when the copy has ended
    let p = prompt(2 * 512 + 50, 3);
    let mut branch = p[..512 + 9].to_vec();
    branch.extend(prompt(300, 8));
    assert_eq!(save(&mut c, &branch, 1, &[1]), Some(d));
    assert_eq!(c.spare_bytes(), TB);
    c.settle();
    assert_eq!(c.spare_bytes(), 0);
    assert_eq!(c.held_bytes(), 3 * TB + 2 * SB);
    // a prefix larger than the whole budget is refused and evicts nothing for it
    assert!(save(&mut c, &prompt(9 * 512 + 50, 4), 9, &[9]).is_none());
    assert!(c.contains(a) && c.contains(d));
    assert_eq!(c.stats().refused, 1);
    // the ledger is whole: given out + free = budget
    assert_eq!(c.ledger.allocated() + c.ledger.free(), c.budget_bytes());
}

/// Chats of four tiles with a state behind each, whose states are most of them, as those of a model
/// with sliding windows are: 40 MiB with all four, 16 with the last one alone.
const SMALL: u64 = 2 * MIB;
const LARGE: u64 = 8 * MIB;

#[test]
fn a_full_store_gives_up_spare_positions_of_the_oldest_chats_before_any_chat() {
    let mut c = HostCache::new(120 * MIB, false);
    let chat = |c: &mut HostCache, i: i32| save_of(c, &prompt(4 * 512 + 50, i), 4, &[1, 2, 3, 4], SMALL, LARGE).unwrap();
    // what fits keeps every position
    let mut ids: Vec<u64> = (1..=3).map(|i| chat(&mut c, i)).collect();
    assert!(ids.iter().all(|&id| c.states_of(id) == [1, 2, 3, 4]));
    assert_eq!((c.stats().dropped_states, c.held_bytes()), (0, 120 * MIB));
    // the fourth takes the room of the oldest ones' positions, the nearest to the start first
    ids.push(chat(&mut c, 4));
    let states: Vec<Vec<u64>> = ids.iter().map(|&id| c.states_of(id)).collect();
    assert_eq!(states, [vec![4], vec![3, 4], vec![1, 2, 3, 4], vec![1, 2, 3, 4]]);
    // seven chats are there where three were, each with the position its next turn goes on from
    ids.extend((5..=7).map(|i| chat(&mut c, i)));
    assert!(ids.iter().all(|&id| c.states_of(id).last() == Some(&4)));
    assert_eq!((c.stats().evictions, c.stats().entries), (0, 7));
    // and only then a whole chat leaves: the one used longest ago
    let last = chat(&mut c, 8);
    assert!(!c.contains(ids[0]) && ids[1..].iter().all(|&id| c.contains(id)));
    assert_eq!((c.states_of(last).last(), c.stats().evictions), (Some(&4), 1));
    c.settle();
    assert_eq!(c.ledger.allocated() + c.ledger.free(), c.budget_bytes());
}

#[test]
fn the_last_position_and_the_one_of_the_turn_before_stay() {
    let mut c = HostCache::new(120 * MIB, false);
    let p = prompt(6 * 512 + 50, 1);
    let a = save_of(&mut c, &p[..4 * 512 + 50], 4, &[1, 2, 3, 4], SMALL, LARGE).unwrap();
    // the next turn, and once more the same prompt (a save that was cut short goes on)
    for _ in 0..2 {
        assert_eq!(save_of(&mut c, &p, 6, &[3, 5, 6], SMALL, LARGE), Some(a));
    }
    assert_eq!(c.states_of(a), [1, 2, 3, 4, 5, 6]);
    // a chat that is read keeps all of them
    c.begin_read(a, 6).unwrap();
    let b = save_of(&mut c, &prompt(4 * 512 + 50, 2), 4, &[1, 2, 3, 4], SMALL, LARGE).unwrap();
    assert_eq!((c.states_of(a).len(), c.states_of(b)), (6, vec![1, 2, 3, 4]));
    assert!(save_of(&mut c, &prompt(9 * 512 + 50, 3), 9, &[9], SMALL, LARGE).is_some());
    assert_eq!(c.states_of(a).len(), 6);
    c.end_read(a, true);
    for i in 4..7 {
        save_of(&mut c, &prompt(4 * 512 + 50, i), 4, &[4], SMALL, LARGE).unwrap();
    }
    assert_eq!(c.states_of(a), [4, 6]);
}

#[test]
fn a_chat_gives_up_its_own_spare_positions_before_another_chat_leaves() {
    let mut c = HostCache::new(66 * MIB, false);
    let p = prompt(8 * 512 + 50, 1);
    let b = save_of(&mut c, &prompt(4 * 512 + 50, 2), 4, &[4], SMALL, LARGE).unwrap();
    let a = save_of(&mut c, &p[..4 * 512 + 50], 4, &[1, 2, 3, 4], SMALL, LARGE).unwrap();
    assert_eq!(c.held_bytes(), 56 * MIB);
    // 16 MiB more, with 10 free
    assert_eq!(save_of(&mut c, &p, 8, &[8], SMALL, LARGE), Some(a));
    assert!(c.contains(b));
    assert_eq!((c.states_of(a), c.stats().dropped_states), (vec![2, 3, 4, 8], 1));
}

/// Memory other processes hold on the pretend host of the test below.
static OTHERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[test]
fn a_host_short_of_memory_bounds_the_store_below_its_budget() {
    use std::sync::atomic::Ordering;
    // a host of 20 MiB; the store's budget (64 MiB) is more than it can ever give
    fn available(held: u64) -> u64 {
        (20 * MIB).saturating_sub(OTHERS.load(Ordering::Relaxed) + held)
    }
    let mut c = HostCache::new(64 * MIB, false);
    c.set_host(available);
    let a = save(&mut c, &prompt(512 + 50, 1), 1, &[1]).unwrap();
    let b = save(&mut c, &prompt(512 + 50, 2), 1, &[1]).unwrap();
    assert_eq!(c.held_bytes(), 2 * (TB + SB));
    // 8 MiB are left on the host: a third conversation of 6 MiB fits without evicting
    let d = save(&mut c, &prompt(512 + 50, 3), 1, &[1]).unwrap();
    assert_eq!((c.stats().entries, c.stats().evictions), (3, 0));
    // another process takes what is left: the next save makes its room out of the store's
    // own entries (the one used least recently), not out of memory the host lacks
    OTHERS.store(2 * MIB, Ordering::Relaxed);
    let e = save(&mut c, &prompt(512 + 50, 4), 1, &[1]).unwrap();
    assert!(!c.contains(a) && c.contains(b) && c.contains(d) && c.contains(e));
    assert_eq!(c.stats().evictions, 1);
    assert!(c.held_bytes() + OTHERS.load(Ordering::Relaxed) <= 20 * MIB);
    // a prefix this host could not hold even with the store empty is refused, and nothing
    // is evicted for it
    assert!(save(&mut c, &prompt(5 * 512 + 50, 5), 5, &[5]).is_none());
    assert_eq!(
        (c.stats().entries, c.stats().evictions, c.stats().refused),
        (3, 1, 1)
    );
}

#[test]
fn spare_segments_of_another_size_go_back_to_the_host_before_fresh_memory_is_mapped() {
    // a host of 20 MiB; the budget (64 MiB) is not what bounds the store
    fn available(held: u64) -> u64 {
        (20 * MIB).saturating_sub(held)
    }
    const HOST: u64 = 20 * MIB;
    let mut c = HostCache::new(64 * MIB, false);
    c.set_host(available);
    // an entry of one engine: three tiles of 4 MiB and a state (14 MiB)
    let a = save(&mut c, &prompt(3 * 512 + 50, 1), 3, &[3]).unwrap();
    assert_eq!(c.mapped_bytes(), 3 * TB + SB);
    // A save of another engine, whose tiles are 6 MiB: two of them and a state (14 MiB).
    // The host has 6 MiB left, so the first entry leaves, and none of its segments is of a
    // size these tiles can take again.
    const TB2: u64 = 6 * MIB;
    let p = prompt(2 * 512 + 50, 2);
    let t = c
        .open_save([9, 9], T, TB2, &p, &[], 2, &[2], 8, SB, 0)
        .unwrap();
    let segs = c.begin_rows(t.entry, 2, TB2).unwrap();
    assert!(!c.contains(a));
    assert_eq!(c.stats().evictions, 1);
    // They went back to the system before the tiles were mapped: the store never has more
    // mapped than the host can give. (Counted as free while still mapped, they would stand
    // beside the new tiles: 26 MiB on a host of 20.)
    assert_eq!(c.spare_bytes(), 0);
    assert_eq!(c.mapped_bytes(), 2 * TB2);
    assert!(c.mapped_bytes() <= HOST);
    for s in &segs {
        unsafe { s.write_bytes(7, TB2 as usize) };
    }
    assert_eq!(c.end_rows(t.entry, 2), 2);
    c.begin_piece(t.entry, SB).unwrap();
    assert!(c.end_state(t.entry, 2, 1, 1));
    assert!(c.mapped_bytes() <= HOST);
    c.settle();
    assert_eq!(c.held_bytes(), 2 * TB2 + SB);
    // A save that cannot fit even with the spare segments returned and every entry gone is
    // refused, and evicts nothing for it.
    assert!(save(&mut c, &prompt(5 * 512 + 50, 3), 5, &[5]).is_none());
    assert!(c.contains(t.entry));
    assert_eq!((c.stats().refused, c.stats().evictions), (1, 1));
}

#[test]
fn a_host_with_room_leaves_the_spare_segments_to_the_save() {
    // the budget bounds this store (5 tiles and 2 states); the host has room to spare
    fn available(held: u64) -> u64 {
        (256 * MIB).saturating_sub(held)
    }
    let mut c = HostCache::new(5 * TB + 2 * SB, false);
    c.set_host(available);
    let a = save(&mut c, &prompt(2 * 512 + 50, 1), 2, &[2]).unwrap();
    let b = save(&mut c, &prompt(2 * 512 + 50, 2), 2, &[2]).unwrap();
    // a third conversation: the older entry leaves for its two tiles
    let p = prompt(2 * 512 + 50, 3);
    let t = c.open_save(ENG, T, TB, &p, &[], 2, &[2], 8, SB, 0).unwrap();
    c.begin_rows(t.entry, 2, TB).unwrap();
    assert!(!c.contains(a) && c.contains(b));
    // its tiles were taken again; its state segment, which the tiles could not use, is
    // still there for the state that follows (nothing made the store return it)
    assert_eq!(c.spare_bytes(), SB);
    c.end_rows(t.entry, 2);
    c.begin_piece(t.entry, SB).unwrap();
    assert!(c.end_state(t.entry, 2, 1, 1));
    assert_eq!(c.spare_bytes(), 0);
    assert_eq!(c.held_bytes(), 4 * TB + 2 * SB);
}

#[test]
fn an_extension_is_charged_only_for_what_it_adds() {
    // room for six tiles and three states, to the byte
    let mut c = HostCache::new(6 * TB + 3 * SB, false);
    let p1 = prompt(4 * 512 + 100, 0);
    let id = save(&mut c, &p1, 4, &[2, 4]).unwrap();
    assert_eq!(c.held_bytes(), 4 * TB + 2 * SB);
    // The next turn: two more tiles and one more position. The budget has exactly that
    // left. The two states the entry keeps are in the ledger already and are not copied
    // again, so they are not charged again.
    let mut p2 = p1.clone();
    p2.extend(prompt(1100, 3));
    assert_eq!(save(&mut c, &p2, 6, &[2, 4, 6]), Some(id));
    assert_eq!(
        (c.stats().refused, c.stats().evictions, c.stats().entries),
        (0, 0, 1)
    );
    assert_eq!(c.held_bytes(), c.budget_bytes());
    assert_eq!((c.tiles_of(id), c.states_of(id)), (6, vec![2, 4, 6]));
    // a save that has nothing to add is not refused by a full budget
    let t = c
        .open_save(ENG, T, TB, &p2, &[], 6, &[2, 4, 6], 8, SB, 0)
        .unwrap();
    assert_eq!((t.entry, t.have_tiles), (id, 6));
    assert_eq!(c.stats().refused, 0);
    // what really does not fit is still refused, and the entry stays as it is
    let mut p3 = p2.clone();
    p3.extend(prompt(600, 4));
    assert!(save(&mut c, &p3, 7, &[2, 4, 6, 7]).is_none());
    assert_eq!(c.stats().refused, 1);
    assert_eq!((c.tiles_of(id), c.states_of(id)), (6, vec![2, 4, 6]));
    // a branch gives back what it cuts: three tiles and a state go, three tiles and a
    // state come, in a budget that has nothing free
    let mut p4 = p2[..3 * 512 + 9].to_vec();
    p4.extend(prompt(3 * 512, 8));
    assert_eq!(save(&mut c, &p4, 6, &[2, 6]), Some(id));
    assert_eq!(c.stats().refused, 1);
    assert_eq!((c.tiles_of(id), c.states_of(id)), (6, vec![2, 6]));
    c.settle();
    assert_eq!(c.held_bytes(), 6 * TB + 2 * SB);
}

#[test]
fn a_ring_image_is_charged_while_it_does_not_reach_the_last_kept_position() {
    const RB: u64 = 2 * MIB;
    let p = prompt(6 * 512 + 100, 0);
    // The first four tiles of a prompt with their position and the rings; then two more
    // tiles and a position, where the save gives way before it takes the rings again.
    let first_turn = |c: &mut HostCache| {
        let t = c
            .open_save(ENG, T, TB, &p, &[], 4, &[4], 8, SB, RB)
            .unwrap();
        c.begin_rows(t.entry, 4, TB).unwrap();
        c.end_rows(t.entry, 4);
        c.begin_piece(t.entry, SB).unwrap();
        assert!(c.end_state(t.entry, 4, 1, 1));
        c.begin_piece(t.entry, RB).unwrap();
        assert!(c.end_ring(t.entry, 0, 1, 1));
        c.settle();
        t.entry
    };
    // room for six tiles, two states, an image, and a second image while the first is
    // replaced
    let mut c = HostCache::new(6 * TB + 2 * SB + 2 * RB, false);
    let id = first_turn(&mut c);
    assert_eq!(c.ring_tiles(id), Some(4));
    let t = c
        .open_save(ENG, T, TB, &p, &[], 6, &[4, 6], 8, SB, RB)
        .unwrap();
    assert_eq!((t.entry, t.have_tiles), (id, 4));
    c.begin_rows(id, 2, TB).unwrap();
    c.end_rows(id, 6);
    c.begin_piece(id, SB).unwrap();
    assert!(c.end_state(id, 6, 1, 1));
    c.settle();
    assert_eq!((c.last_state_of(id), c.ring_tiles(id)), (6, Some(4)));
    assert_eq!(c.budget_bytes() - c.held_bytes(), RB);
    // The save that goes on has no tile and no position left to add. It is charged for the
    // image it still owes, and there is exactly room for that.
    assert!(c
        .open_save(ENG, T, TB, &p, &[], 6, &[4, 6], 8, SB, RB)
        .is_some());
    c.begin_piece(id, RB).unwrap();
    assert!(c.end_ring(id, 0, 1, 1));
    c.settle();
    assert_eq!(c.ring_tiles(id), Some(6));
    assert_eq!(c.held_bytes(), 6 * TB + 2 * SB + RB);
    // With an image that reaches the last kept position the same save asks for nothing:
    // a budget with nothing free does not refuse it.
    let mut full = HostCache::new(6 * TB + 2 * SB + RB, false);
    let fid = first_turn(&mut full);
    // (in this budget the two new tiles and the position fit, a second image beside the
    // first does not: the extension is refused before anything is cut or copied)
    assert!(full
        .open_save(ENG, T, TB, &p, &[], 6, &[4, 6], 8, SB, RB)
        .is_none());
    assert_eq!(full.stats().refused, 1);
    assert_eq!((full.tiles_of(fid), full.ring_tiles(fid)), (4, Some(4)));
    // an engine without rings is charged for none
    assert!(full
        .open_save(ENG, T, TB, &p, &[], 6, &[4, 6], 8, SB, 0)
        .is_some());
    assert_eq!(full.stats().refused, 1);
    assert_eq!((c.stats().refused, c.stats().evictions), (0, 0));
}

#[test]
fn a_save_copies_only_the_states_its_entry_will_keep() {
    // an entry with eight positions (its cap) and rows up to tile 18; the device keeps the
    // new last position, one the entry has, and an early one the entry dropped long ago
    let have: Vec<u64> = (10..=17).collect();
    assert_eq!(states_due(&have, &[3, 11, 18], 18, 8), vec![18]);
    // (the early one would leave again at once: eight positions lie above it)
    // with room for one more position than that, it still would; with room for two, it stays
    assert_eq!(states_due(&have, &[3, 11, 18], 18, 9), vec![18]);
    assert_eq!(states_due(&have, &[3, 11, 18], 18, 10), vec![3, 18]);
    // a position past the entry's rows is never copied, and a new entry takes the last ones
    assert_eq!(states_due(&have, &[18, 19], 18, 8), vec![18]);
    assert_eq!(states_due(&[], &[1, 5, 7, 8], 8, 2), vec![7, 8]);
    assert_eq!(states_due(&[], &[1, 5, 7, 8], 8, 8), vec![1, 5, 7, 8]);
    // the charge follows: the early position is not paid for
    let mut c = HostCache::new(256 * MIB, false);
    let p = prompt(18 * 512 + 100, 0);
    let id = save(&mut c, &p, 17, &have).unwrap();
    assert_eq!(c.states_of(id).len(), 8);
    let held = c.held_bytes();
    // room for one tile and one state exactly
    let mut tight = HostCache::new(held + TB + SB, false);
    let tid = save(&mut tight, &p, 17, &have).unwrap();
    let t = tight
        .open_save(ENG, T, TB, &p, &[], 18, &[3, 11, 18], 8, SB, 0)
        .unwrap();
    assert_eq!((t.entry, tight.stats().refused), (tid, 0));
}

#[test]
fn among_equal_resume_points_the_entry_used_last_is_chosen() {
    let mut c = HostCache::new(256 * MIB, false);
    // two conversations with the same first tile (a system prompt), each with a kept
    // position at its end
    let sys = prompt(600, 1);
    let mut a = sys.clone();
    a.extend(prompt(5 * 512, 2));
    let mut b = sys.clone();
    b.extend(prompt(3 * 512, 3));
    let ia = save(&mut c, &a, 5, &[1, 5]).unwrap();
    let ib = save(&mut c, &b, 3, &[1, 3]).unwrap();
    assert_ne!(ia, ib);
    // a third prompt shares only that tile: both entries offer row 512, and the one used
    // last is taken
    let mut d = sys.clone();
    d.extend(prompt(900, 4));
    let f = c.find(ENG, T, &d, &[], true, true).unwrap();
    assert_eq!((f.entry, f.pos), (ib, 512));
    c.begin_read(ia, 1).unwrap();
    c.end_read(ia, true);
    assert_eq!(c.find(ENG, T, &d, &[], true, true).unwrap().entry, ia);
    // a further point is taken whichever entry was used last
    c.begin_read(ia, 1).unwrap();
    c.end_read(ia, true);
    let mut b2 = b.clone();
    b2.extend(prompt(300, 9));
    let f = c.find(ENG, T, &b2, &[], true, true).unwrap();
    assert_eq!((f.entry, f.pos), (ib, 3 * 512));
}

#[test]
fn today_s_choices_and_charges() {
    // which place to resume from: the further point, then the entry used last
    assert!(hc_resume_better(1024, 1, 512, 9));
    assert!(!hc_resume_better(512, 9, 1024, 1));
    assert!(hc_resume_better(512, 9, 512, 1) && !hc_resume_better(512, 1, 512, 9));
    // which entry a save goes into: one it continues, the one it shares the most with
    assert!(hc_continue_pick(true, true, 4, 6, 3));
    assert!(!hc_continue_pick(true, true, 3, 6, 3));
    assert!(!hc_continue_pick(true, true, 2, 6, 0));
    assert!(!hc_continue_pick(false, true, 4, 6, 3) && !hc_continue_pick(true, false, 4, 6, 3));
    // what a save adds: two new tiles, one new state of three, a ring image
    assert_eq!(hc_save_need(6, 4, TB, 3, 2, SB, true, SB), 2 * TB + 2 * SB);
    assert_eq!(hc_save_need(6, 6, TB, 3, 3, SB, false, SB), 0);
    // the rings are copied (and charged) for an entry without an image and for one whose
    // image does not reach its last kept position, on an engine that has rings
    assert!(hc_ring_due(SB, true, false, 0, 6) && hc_ring_due(SB, true, true, 4, 6));
    assert!(!hc_ring_due(SB, true, true, 6, 6) && !hc_ring_due(0, true, false, 0, 6));
    assert!(!hc_ring_due(SB, false, true, 4, 6));
    // spare segments count for the allocations that take them again
    assert_eq!(hc_spare_credit(3, 2, TB), 2 * TB);
    assert_eq!(hc_spare_credit(1, 2, TB), TB);
    assert_eq!(hc_take_now(10 * MIB, 4 * MIB, 2 * MIB), 6 * MIB);
    assert_eq!(hc_take_now(5 * MIB, 4 * MIB, 2 * MIB), 5 * MIB);
    // ... and the others go back when the host is short, not before
    assert!(hc_spares_return(12 * MIB, 6 * MIB, 0, 14 * MIB));
    assert!(!hc_spares_return(12 * MIB, 12 * MIB, 0, 14 * MIB));
    assert!(!hc_spares_return(12 * MIB, 6 * MIB, 0, 0));
}

#[test]
fn room_arithmetic_matches_exact_sums_at_every_size() {
    // the overflow-free forms agree with the exact (128-bit) sums, the host figure of a
    // host that was not read (u64::MAX) and budgets of any size included
    let v = [
        0u64,
        1,
        2,
        7,
        MIB,
        64 * MIB,
        1 << 40,
        u64::MAX / 2,
        u64::MAX - 1,
        u64::MAX,
    ];
    let w = |x: u64| x as u128;
    for &x in &v {
        for &y in &v {
            for &z in &v {
                let take = w(x).min(w(y) + w(z)) as u64;
                assert_eq!(hc_take_now(x, y, z), take, "take_now({x}, {y}, {z})");
                let ret = w(y) + w(z) < w(x);
                assert_eq!(
                    hc_spares_return(x, y, z, 1),
                    ret,
                    "spares_return({x}, {y}, {z})"
                );
                let fits = w(x) + w(y) <= w(z);
                let fit = crate::decisions::hc_budget_fits(x, y, z);
                assert_eq!(fit, fits, "budget_fits({x}, {y}, {z})");
            }
        }
    }
}

#[test]
fn a_save_cut_short_keeps_the_tiles_that_finished_and_a_failed_one_leaves_nothing() {
    let mut c = HostCache::new(256 * MIB, false);
    let p = prompt(6 * 512 + 100, 0);
    let t = c.open_save(ENG, T, TB, &p, &[], 6, &[6], 8, SB, 0).unwrap();
    assert!(c.begin_rows(t.entry, 6, TB).is_some());
    // while the rows are written the entry cannot be read, found or evicted
    assert!(c.find(ENG, T, &p, &[], true, true).is_none());
    assert!(c.begin_read(t.entry, 1).is_none());
    assert_eq!(c.evictable(None), 0);
    // a request took the card after 4 tiles: the entry holds exactly those
    assert_eq!(c.end_rows(t.entry, 4), 4);
    assert_eq!(c.held_bytes(), 4 * TB);
    // without a state nothing can resume from it yet
    assert!(c.find(ENG, T, &p, &[], true, true).is_none());
    // the save goes on later: the same entry, from the tiles it has
    let t2 = c.open_save(ENG, T, TB, &p, &[], 6, &[6], 8, SB, 0).unwrap();
    assert_eq!((t2.entry, t2.have_tiles), (t.entry, 4));
    c.begin_rows(t2.entry, 2, TB).unwrap();
    assert_eq!(c.end_rows(t2.entry, 6), 6);
    // a state whose copy did not finish is not kept; one that finished is
    c.begin_piece(t2.entry, SB).unwrap();
    // (one of its two pieces did not arrive)
    assert!(!c.end_state(t2.entry, 6, 1, 2));
    assert!(c.states_of(t2.entry).is_empty());
    assert_eq!(c.held_bytes(), 6 * TB);
    c.begin_piece(t2.entry, SB).unwrap();
    assert!(c.end_state(t2.entry, 6, 2, 2));
    assert_eq!(c.find(ENG, T, &p, &[], true, true).unwrap().pos, 6 * 512);
    // a copy that failed drops the whole entry and gives its bytes back
    c.begin_rows(t2.entry, 1, TB).unwrap();
    c.fail(t2.entry);
    assert!(!c.contains(t2.entry));
    assert_eq!(c.held_bytes(), 0);
    // so does a restore that failed
    let id = save(&mut c, &p, 6, &[6]).unwrap();
    assert!(c.begin_read(id, 6).is_some());
    c.end_read(id, false);
    assert!(!c.contains(id));
    assert_eq!(c.held_bytes(), 0);
}

#[test]
fn a_save_cut_short_before_its_first_tile_leaves_no_entry() {
    let mut c = HostCache::new(256 * MIB, false);
    let p = prompt(3 * 512 + 100, 0);
    let t = c.open_save(ENG, T, TB, &p, &[], 3, &[3], 8, SB, 0).unwrap();
    c.begin_rows(t.entry, 3, TB).unwrap();
    assert_eq!(c.end_rows(t.entry, 0), 0);
    assert!(!c.contains(t.entry));
    assert_eq!(c.held_bytes(), 0);
}

#[test]
fn an_entry_keeps_no_more_positions_than_its_cap_and_never_drops_the_last_one() {
    let mut c = HostCache::new(256 * MIB, false);
    let p = prompt(8 * 512 + 100, 0);
    let id = save(&mut c, &p, 8, &[1, 2, 4, 6, 8]).unwrap();
    c.trim_states(id, 3, 8);
    assert_eq!(c.states_of(id), vec![4, 6, 8]);
    c.trim_states(id, 1, 4);
    assert_eq!(c.states_of(id), vec![4]);
    assert_eq!(c.held_bytes(), 8 * TB + SB);
}

#[test]
fn the_ring_image_is_replaced_whole_or_dropped() {
    let mut c = HostCache::new(256 * MIB, false);
    let p = prompt(2 * 512 + 100, 0);
    let id = save(&mut c, &p, 2, &[2]).unwrap();
    c.begin_piece(id, SB).unwrap();
    assert!(c.end_ring(id, 700, 1, 1));
    assert!(c.has_ring(id));
    assert_eq!(c.begin_read(id, 2).unwrap().ring.unwrap().1, 700);
    c.end_read(id, true);
    let held = c.held_bytes();
    // a newer image replaces it
    c.begin_piece(id, SB).unwrap();
    assert!(c.end_ring(id, 900, 1, 1));
    assert_eq!(c.held_bytes(), held);
    // a copy that did not finish drops the piece and keeps the entry
    c.begin_piece(id, SB).unwrap();
    assert!(!c.end_ring(id, 950, 0, 1));
    assert_eq!(c.held_bytes(), held);
    assert!(c.contains(id));
}

#[test]
fn the_budget_is_checked_against_what_the_host_can_give() {
    let gib = 1u64 << 30;
    let mem = crate::hostmem::HostMemory::of_host(40 * gib);
    let ring = 256 * MIB;
    // asked for and fits
    assert_eq!(
        resolve_budget(Some(16 * gib), ring, &mem).unwrap().0,
        16 * gib
    );
    // asked for and does not fit: an error with both numbers
    let e = resolve_budget(Some(40 * gib), ring, &mem).unwrap_err();
    assert!(e.contains("40.00 GiB") && e.contains("40.25 GiB"), "{e}");
    // off
    assert_eq!(resolve_budget(Some(0), ring, &mem).unwrap().0, 0);
    // the default never exceeds what is available (today: one part in four)
    let d = resolve_budget(None, ring, &mem).unwrap().0;
    assert!(d <= 40 * gib);
    assert_eq!(d, (40 * gib - ring) / 4);
    assert_eq!(crate::decisions::hc_default_share(), 4);
}

#[test]
fn a_limit_that_cannot_be_read_takes_no_default_budget() {
    let gib = 1u64 << 30;
    let beside = 384 * MIB;
    let mut mem = crate::hostmem::HostMemory::of_host(40 * gib);
    mem.unread = Some("memory.max of its own group cannot be read (Permission denied)".into());
    // no default: the cache is off, and the line says why and how to turn it on
    let (b, how) = resolve_budget(None, beside, &mem).unwrap();
    assert_eq!(b, 0);
    assert!(
        how.starts_with("off: the memory limit of this process is not established (memory.max of its own group cannot be read")
            && how.contains("--cache-ram <GB> turns it on"),
        "{how}"
    );
    // a budget the operator names is honoured, checked against what could be read
    let (b, how) = resolve_budget(Some(8 * gib), beside, &mem).unwrap();
    assert_eq!(b, 8 * gib);
    assert!(how.contains("not established"), "{how}");
    assert!(resolve_budget(Some(40 * gib), beside, &mem).is_err());
    assert_eq!(resolve_budget(Some(0), beside, &mem).unwrap().0, 0);
    // with the limits established the default is the share, as before
    mem.unread = None;
    assert_eq!(
        resolve_budget(None, beside, &mem).unwrap().0,
        (40 * gib - beside) / 4
    );
    // today's rule in one line
    assert!(crate::decisions::hc_default_allowed(true));
    assert!(!crate::decisions::hc_default_allowed(false));
}

#[test]
fn memory_beside_the_store_is_asked_for_and_entries_leave_for_it() {
    // a host of 20 MiB; the budget (64 MiB) is not what bounds the store
    fn available(held: u64) -> u64 {
        (20 * MIB).saturating_sub(held)
    }
    let mut c = HostCache::new(64 * MIB, false);
    c.set_host(available);
    // an empty store: what the host has is what can be had
    assert_eq!(c.admit_beside("a ring", 20 * MIB).unwrap().left(), 20 * MIB);
    assert!(c.admit_beside("a ring", 20 * MIB + 1).is_err());
    // two entries, 10 MiB and 6 MiB: 4 MiB of the host are left
    let a = save(&mut c, &prompt(2 * 512 + 50, 1), 2, &[2]).unwrap();
    let b = save(&mut c, &prompt(512 + 50, 2), 1, &[1]).unwrap();
    c.settle();
    assert_eq!(c.mapped_bytes(), 16 * MIB);
    // what fits as things are evicts nothing
    assert_eq!(c.admit_beside("a buffer", 4 * MIB).unwrap().left(), 4 * MIB);
    assert_eq!((c.stats().evictions, c.stats().entries), (0, 2));
    // More than the host has left: the entry used least recently leaves, its memory goes
    // back to the system, and then the 8 MiB are there.
    let leave = c.admit_beside("its pinned transfer ring", 8 * MIB).unwrap();
    assert_eq!(leave.left(), 8 * MIB);
    assert!(!c.contains(a) && c.contains(b));
    assert_eq!((c.stats().evictions, c.spare_bytes()), (1, 0));
    assert_eq!(c.mapped_bytes(), 6 * MIB);
    // More than the host has even with every entry gone: refused with the numbers, and
    // nothing leaves for it.
    let e = c
        .admit_beside("its pinned transfer ring", 21 * MIB)
        .unwrap_err();
    assert!(
        e.contains("its pinned transfer ring needs 0.02 GiB of host memory, and 0.01 GiB are available now")
            && e.contains("the cache could give back 0.01 GiB"),
        "{e}"
    );
    assert!(c.contains(b));
    assert_eq!(c.stats().evictions, 1);
    // an entry a copy reads does not leave for it either
    c.begin_read(b, 1).unwrap();
    assert!(c.admit_beside("a buffer", 16 * MIB).is_err());
    assert!(c.contains(b));
    c.end_read(b, true);
    assert!(c.admit_beside("a buffer", 16 * MIB).is_ok());
    assert!(!c.contains(b));
    // a store that asks no host (tests of other things) admits what it is asked
    let mut plain = HostCache::new(64 * MIB, false);
    assert!(plain.admit_beside("a ring", 1 << 40).is_ok());
}

#[test]
fn the_prefix_store_gives_way_to_a_models_expert_store_and_never_the_reverse() {
    // a host of 20 MiB with 16 MiB in two entries (the budget, 64 MiB, is not the bound)
    fn available(held: u64) -> u64 {
        (20 * MIB).saturating_sub(held)
    }
    let shared = SharedCache::on_host(64 * MIB, 0, available);
    let (a, b) = {
        let mut c = shared.inner.lock().unwrap();
        let a = save(&mut c, &prompt(2 * 512 + 50, 1), 2, &[2]).unwrap();
        let b = save(&mut c, &prompt(512 + 50, 2), 1, &[1]).unwrap();
        c.settle();
        (a, b)
    };
    let store = |need| shared.admit_beside("the MoE expert store", need);
    // what the host has left: no entry leaves
    assert_eq!(store(4 * MIB).unwrap().left(), 4 * MIB);
    assert_eq!(shared.stats().evictions, 0);
    // more: the entry used least recently leaves for the experts, and the counters say so
    assert_eq!(store(8 * MIB).unwrap().left(), 8 * MIB);
    {
        let c = shared.inner.lock().unwrap();
        assert!(!c.contains(a) && c.contains(b));
    }
    assert_eq!(shared.stats().evictions, 1);
    // more than the host has with every entry gone: the load is refused with the numbers,
    // and the entries stay
    let e = store(21 * MIB).unwrap_err();
    assert!(
        e.contains("the MoE expert store needs") && e.contains("the cache could give back"),
        "{e}"
    );
    assert!(shared.inner.lock().unwrap().contains(b));
    // the other way round: with the experts' memory taken, a save that finds no room on the
    // host is not made, and no expert memory is given back for it
    fn after_experts(held: u64) -> u64 {
        (20 * MIB).saturating_sub(14 * MIB + held)
    }
    let mut c = shared.inner.lock().unwrap();
    c.set_host(after_experts);
    assert!(save(&mut c, &prompt(2 * 512 + 50, 3), 2, &[2]).is_none());
}

#[test]
fn a_limit_that_stops_being_readable_stops_the_growth_of_an_unnamed_budget() {
    // a host with room to spare; the budget (64 MiB) is not what bounds the store
    fn available(held: u64) -> u64 {
        (256 * MIB).saturating_sub(held)
    }
    let unread = |named: bool| HostSource::Made {
        available,
        limits_known: false,
        budget_named: named,
    };
    let mut c = HostCache::new(64 * MIB, false);
    c.set_host(available);
    let a = save(&mut c, &prompt(2 * 512 + 50, 1), 2, &[2]).unwrap();
    c.settle();
    let mapped = c.mapped_bytes();
    assert_eq!(mapped, 2 * TB + SB);
    // The limit of the process can no longer be read, and nobody named the budget: the
    // store takes no fresh memory. Nothing is asked for beside it, and no entry leaves
    // for that (what it would give back does not count either).
    c.host = unread(false);
    let e = c
        .admit_beside("its pinned transfer ring", 2 * MIB)
        .unwrap_err();
    assert!(e.contains("0.00 GiB are available now"), "{e}");
    assert!(c.contains(a));
    assert_eq!(c.stats().evictions, 0);
    // A save goes on with the memory the store has: the older entry leaves for it and
    // its segments are taken again; nothing more is mapped.
    let b = save(&mut c, &prompt(2 * 512 + 50, 2), 2, &[2]).unwrap();
    assert!(!c.contains(a) && c.contains(b));
    c.settle();
    assert_eq!(c.mapped_bytes(), mapped);
    // a larger one does not fit in what the store has, and is refused
    assert!(save(&mut c, &prompt(3 * 512 + 50, 3), 3, &[3]).is_none());
    assert!(c.contains(b));
    // A budget the operator named is the operator's word: the store goes on counting what
    // could be read.
    c.host = unread(true);
    assert!(c.admit_beside("its pinned transfer ring", 2 * MIB).is_ok());
    assert!(save(&mut c, &prompt(3 * 512 + 50, 3), 3, &[3]).is_some());
    assert_eq!(c.stats().entries, 2);
    // today's rule in one place
    use crate::decisions::hc_host_counted as counted;
    assert_eq!((counted(true, false, 7), counted(false, true, 7)), (7, 7));
    assert_eq!(counted(false, false, 7), 0);
}

#[test]
fn a_segment_a_copy_did_not_finish_goes_back_to_the_system_at_once() {
    fn available(held: u64) -> u64 {
        (20 * MIB).saturating_sub(held)
    }
    let mut c = HostCache::new(64 * MIB, false);
    c.set_host(available);
    let p = prompt(4 * 512 + 50, 1);
    let t = c.open_save(ENG, T, TB, &p, &[], 4, &[4], 8, SB, 0).unwrap();
    // four tiles are mapped for the copy (16 of the host's 20 MiB); a fifth would not be
    assert!(c.begin_rows(t.entry, 6, TB).is_none());
    assert_eq!(c.mapped_bytes(), 0);
    let segs = c.begin_rows(t.entry, 4, TB).unwrap();
    assert_eq!(c.mapped_bytes(), 4 * TB);
    unsafe { segs[0].write_bytes(1, TB as usize) };
    // The copy is cut after one tile. The three it did not finish were never written:
    // they are not memory the store has, so they are unmapped, not kept as spare segments
    // (which count as memory at hand for the next allocation).
    assert_eq!(c.end_rows(t.entry, 1), 1);
    assert_eq!((c.spare_bytes(), c.mapped_bytes()), (0, TB));
    // the same for a state whose copy is cut
    c.begin_piece(t.entry, SB).unwrap();
    assert_eq!(c.mapped_bytes(), TB + SB);
    assert!(!c.end_state(t.entry, 1, 0, 1));
    assert_eq!((c.spare_bytes(), c.mapped_bytes()), (0, TB));
    // and for everything a failed copy was writing
    let segs = c.begin_rows(t.entry, 2, TB).unwrap();
    assert_eq!(segs.len(), 2);
    c.fail(t.entry);
    assert_eq!(c.mapped_bytes(), c.spare_bytes());
    assert!(c.spare_bytes() <= TB);
    c.settle();
    assert_eq!((c.mapped_bytes(), c.held_bytes()), (0, 0));
}

#[test]
fn digests_tell_configurations_apart() {
    assert_eq!(
        digest128(b"model a, ctx 4096"),
        digest128(b"model a, ctx 4096")
    );
    assert_ne!(
        digest128(b"model a, ctx 4096"),
        digest128(b"model a, ctx 8192")
    );
    assert_ne!(digest128(b""), digest128(b"\0"));
    assert_ne!(digest128(b"abcdefgh"), digest128(b"abcdefgi"));
}

#[test]
fn hc_room_does_not_overflow_when_host_avail_is_u64_max() {
    assert_eq!(
        crate::decisions::hc_room(1024, u64::MAX, 4096),
        crate::decisions::HcRoom::HcFits
    );
}

/// A prompt from a file comes in block by block, and nothing resumes from it before its state is
/// there; a file is written from an entry only while it holds that prompt.
#[test]
fn a_prompt_from_a_file_is_one_to_resume_from_only_when_all_of_it_is_there() {
    let mut c = HostCache::new(24 * MIB, false);
    let p = prompt(3 * 512 + 1, 0);
    let first = c.open_incoming(ENG, T, &p, &[], 3, [TB, SB]).unwrap();
    let put = |c: &mut HostCache, id, at: u64, state: bool| {
        let mut b = c.take_block(id, if state { SB } else { TB }).unwrap();
        b.as_mut_slice().fill(at as u8 + 1);
        c.put_block(id, at, state, b, 70 + at)
    };
    assert!(!put(&mut c, first, 0, true), "a state without rows");
    for at in 0..3 {
        assert!(!put(&mut c, first, at + 1, false), "a tile out of order");
        assert!(put(&mut c, first, at, false));
        assert!(!put(&mut c, first, at, false), "a tile twice");
        assert!(c.find(ENG, T, &p, &[], true, true).is_none() && c.saved_prompts(ENG).is_empty());
    }
    assert!(put(&mut c, first, 3, true) && !put(&mut c, first, 3, true));
    // (what was given back is not charged)
    assert_eq!(c.held_bytes(), 3 * TB + SB);
    assert_eq!(c.find(ENG, T, &p, &[], true, true).unwrap().pos, 3 * 512);
    let want = SavedPrompt { entry: first, tokens: p.clone(), images: vec![], states: vec![3] };
    assert_eq!((c.saved_prompts(ENG), c.saved_prompts([7, 7])), (vec![want], vec![]));

    // it goes out in slices with its checksums, and only for this prompt
    let mut out = vec![0; 1000];
    assert_eq!(c.copy_out(first, &p, &[], 3, Some(2), TB as usize - 1000, &mut out), Ok(Some(72)));
    assert_eq!(out, [3; 1000]);
    assert_eq!(c.copy_out(first, &p, &[], 3, None, 0, &mut out), Ok(Some(73)));
    assert_eq!(out, [4; 1000]);
    for (ids, tiles, block) in [(prompt(3 * 512 + 1, 5), 3, Some(0)), (p.clone(), 4, Some(0)), (p.clone(), 3, Some(3)), (p.clone(), 2, None)] {
        assert!(c.copy_out(first, &ids, &[], tiles, block, 0, &mut out).is_err(), "{tiles} {block:?}");
    }

    // one that can never fit changes nothing; one that fits takes the place of the oldest
    assert!(c.open_incoming(ENG, T, &p, &[], 9, [TB, SB]).unwrap_err().contains("--cache-ram"));
    assert_eq!(c.saved_prompts(ENG).len(), 1);
    let q = prompt(4 * 512 + 1, 9);
    let second = c.open_incoming(ENG, T, &q, &[], 4, [TB, SB]).unwrap();
    for at in 0..4 {
        assert!(put(&mut c, second, at, false));
    }
    assert!(put(&mut c, second, 4, true));
    assert!(c.copy_out(first, &p, &[], 3, Some(0), 0, &mut out).is_err(), "it was dropped for the other");
    let left: Vec<u64> = c.saved_prompts(ENG).iter().map(|s| s.entry).collect();
    assert_eq!(left, [second]);
    // a file that ended early leaves nothing, and its blocks have no place to go
    let third = c.open_incoming(ENG, T, &p, &[], 1, [TB, SB]).unwrap();
    let late = c.take_block(third, TB).unwrap();
    c.drop_incoming(third);
    c.drop_incoming(second);
    c.settle();
    assert!(!c.put_block(third, 0, false, late, 1) && c.take_block(third, TB).is_none());
    assert_eq!(c.saved_prompts(ENG).len(), 1);
}

/// A lane saves a chat while the file of another comes in that starts like it: each block goes to
/// the entry of its own chat, and a file that fails takes nothing with it.
#[test]
fn a_file_never_goes_into_a_chat_that_a_lane_saves() {
    let a = prompt(12 * 512 + 1, 0);
    let mut b = a.clone();
    b[5 * 512..].iter_mut().for_each(|t| *t += 1_000_000);
    // (the lane's slices end where the file has just come to)
    for (first, whole) in [(8, true), (12, true), (8, false)] {
        let mut c = HostCache::new(256 * MIB, false);
        let file = c.open_incoming(ENG, T, &a, &[], 12, [TB, SB]).unwrap();
        let put = |c: &mut HostCache, at: u64, state: bool| {
            let mut block = c.take_block(file, if state { SB } else { TB }).unwrap();
            block.as_mut_slice().fill(0xAA);
            c.put_block(file, at, state, block, 70 + at)
        };
        let slice = |c: &mut HostCache, upto: u64| {
            let t = c.open_save(ENG, T, TB, &b, &[], 12, &[12], 4, SB, 0).unwrap();
            for m in c.begin_rows(t.entry, upto - t.have_tiles, TB).unwrap() {
                // SAFETY: the segment has a tile's bytes.
                unsafe { std::ptr::write_bytes(m, 0xBB, TB as usize) };
            }
            c.end_rows(t.entry, upto);
            t.entry
        };
        assert!((0..first).all(|at| put(&mut c, at, false)));
        let lane = slice(&mut c, first);
        assert_ne!(lane, file);
        assert!(!whole || (first..12).all(|at| put(&mut c, at, false)) && put(&mut c, 12, true));
        c.drop_incoming(file);
        assert_eq!(c.entries.contains_key(&file), whole);
        slice(&mut c, 12);
        for (id, byte) in [(lane, 0xBB), (file, 0xAA)] {
            // SAFETY: held tiles.
            assert!(c.entries.get(&id).map_or(!whole && id == file, |e| e.rows.len() == 12 && e.rows.iter().all(|s| unsafe { *s.map.as_ptr() } == byte)));
        }
        // whole, it is an entry like any other, which a lane may go on with, and the file does not
        if whole {
            let t = c.open_save(ENG, T, TB, &[&a[..], &prompt(600, 5)].concat(), &[], 13, &[13], 4, SB, 0).unwrap();
            assert_eq!((t.entry, t.have_tiles), (file, 12));
            assert!(!put(&mut c, 12, false));
        }
    }
}

#[test]
fn a_thread_that_waits_for_a_change_sees_every_one() {
    let c = SharedCache::new(24 * MIB, 0, false, true);
    let now = c.wait_change(u64::MAX, std::time::Duration::ZERO);
    assert_eq!(c.wait_change(now, std::time::Duration::from_millis(1)), now);
    std::thread::scope(|s| {
        let waits = s.spawn(|| c.wait_change(now, std::time::Duration::from_secs(60)));
        c.publish(&c.inner.lock().unwrap());
        assert_eq!(waits.join().unwrap(), now + 1);
    });
}

#[test]
fn snapshot_borrows_only_complete_matching_entries_and_drops_aborted_work() {
    let mut store = HostCache::new(8 * MIB, false);
    let tokens = [3, 5, 8, 13];
    for commit in [false, true] {
        let id = store.open_incoming([7, 8], 4, &tokens, &[], 1, [128, 16]).unwrap();
        let mut row = store.take_block(id, 128).unwrap();
        row.as_mut_slice().fill(19);
        assert!(store.put_filled(id, 0, false, row, None));
        assert!(store.snapshot_for([7, 8], &tokens, 4).is_none());
        assert!(store.snapshot_body(id, 128).is_none());
        if !commit {
            store.drop_incoming(id);
            store.settle();
            assert_eq!(store.held_bytes(), 0);
            continue;
        }
        let dir = store.take_block(id, 16).unwrap();
        assert!(store.put_filled(id, 1, true, dir, None));
        assert!(store.snapshot_for([7, 8], &tokens, 4).is_none());
        store.filled(id, 1, 1);
        assert_eq!(store.snapshot_for([7, 8], &tokens, 4), Some((id, 4)));
        assert!(store.snapshot_for([7, 8], &tokens, 3).is_none());
        assert!(store.snapshot_for([7, 9], &tokens, 4).is_none());
        assert!(store.snapshot_for([7, 8], &[3, 5, 8, 14], 4).is_none());
        assert!(store.snapshot_body(id, u64::MAX).is_none());
        assert_eq!(store.snapshot_body(id, 128).unwrap(), &[19; 128]);
    }
}
