//! The save a request does not wait for: with several lanes, the prompt a lane held goes to host memory
//! behind the first token of the request that writes over it. Before a row or a kept position is written,
//! what the save still lacks of it is copied; the rest follows between the lanes' steps, a piece at a
//! time, or at once while the card is idle.

use super::*;
use crate::{cache_ram::Block, verified::{hc_new_tiles, hc_resume_valid}};
use std::time::Duration;

/// Milliseconds the rest of a save may take of each second in which lanes write. Their steps wait for it,
/// so this is what they lose.
const SHARE: f64 = 20.0;

/// The bytes of one slice of it: about 3 ms. (No piece of a tile or a state is larger, [`in_pieces`].)
const SLICE: u64 = 8 << 20;

/// The bytes of whole tiles one copy moves at most. Their rows lie together on the card, and one copy keeps all
/// its threads busy: a copy for every tile took four times as long.
const BATCH: u64 = 256 << 20;

/// A tile or a state on its way.
struct Part {
    at: u64,
    block: Block,
    /// Its pieces that have arrived, and their checksums.
    done: usize,
    sums: Sums,
}

/// A prompt some request may write over, on its way to host memory.
pub(super) struct Behind {
    entry: u64,
    /// Whole tiles that have arrived, and those that are to.
    tiles: u64,
    upto: u64,
    /// Its kept positions that have not: whole tiles, and the slot, ascending.
    pub(super) left: Vec<(u64, usize)>,
    /// Those of them the conversation cannot do without: its last one, and the last turn's.
    must: Vec<u64>,
    /// A slot the running request may write to without its state being saved first: one of the others.
    spare: Option<usize>,
    /// The positions an entry keeps.
    cap: u64,
    /// The tile and the state that have arrived in part.
    parts: [Option<Part>; 2],
    pub(super) bytes: u64,
    ms: f64,
    /// The rows that are read again if none of it comes, and the seconds requests have waited for it.
    again: u64,
    waited_s: f64,
    /// Its copies as one: they tell the rate of the next ones.
    pub(super) moved: crate::synapse::xfer::XferStats,
}

/// What a copy is for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Goal {
    /// The rows of the first so many tiles are about to be written.
    Tiles(u64),
    /// This slot is.
    Slot(usize),
    /// A request goes on from there: the rows of the first so many tiles, then this slot.
    From(u64, Option<usize>),
    /// Nothing is: about so many bytes of what is left.
    Rest(u64),
    /// The same of what the conversation cannot do without.
    Must(u64),
}

/// When the next slice of the rest is due while lanes write.
// TODO(rusty-bends-overhaul): over any time, the slices take at most SHARE of it and one slice.
#[derive(Default)]
pub(crate) struct Share {
    credit_ms: f64,
}

/// One more copy among those of `all`.
fn note(all: &mut crate::synapse::xfer::XferStats, st: &crate::synapse::xfer::XferStats) {
    (all.bytes, all.commands) = (all.bytes + st.bytes, all.commands + st.commands);
    (all.wall_s, all.sum_s) = (all.wall_s + st.wall_s, all.sum_s + st.sum_s);
}

impl Behind {
    /// What `goal` asks for next, of what has not arrived: whether it is a state, where, and its slot.
    fn next(&self, goal: Goal) -> Option<(bool, u64, usize)> {
        let tile = (self.tiles < self.upto).then_some((false, self.tiles, 0));
        let state = |s: &(u64, usize)| (true, s.0, s.1);
        // (the furthest position first: the next turn goes on from it)
        let must = || tile.or_else(|| self.left.iter().rev().find(|s| self.must.contains(&s.0)).map(state));
        match goal {
            Goal::Tiles(n) => tile.filter(|t| t.1 < n),
            Goal::Slot(slot) => self.left.iter().find(|s| s.1 == slot).map(state),
            Goal::From(n, slot) => tile.filter(|t| t.1 < n).or_else(|| self.left.iter().find(|s| Some(s.1) == slot).map(state)),
            Goal::Rest(_) => must().or_else(|| self.left.last().map(state)),
            Goal::Must(_) => must(),
        }
    }
}

impl Share {
    /// A step of the lanes took `step`: the bytes that may be copied before the next one.
    pub(crate) fn due(&mut self, step: Duration) -> Option<u64> {
        self.credit_ms = (self.credit_ms + step.as_secs_f64() * SHARE).min(SHARE);
        (self.credit_ms > 0.0).then_some(SLICE)
    }

    pub(crate) fn took(&mut self, slice: Duration) {
        self.credit_ms -= slice.as_secs_f64() * 1e3;
    }
}

impl HostTier {
    /// This share is one of several lanes': what a request writes over is saved behind its first token.
    /// (Not with a drafter's rings: every step writes to them.)
    pub(crate) fn saving_behind(mut self) -> Self {
        self.may_wait = self.ring_bytes == 0;
        self
    }

    /// The prompt `table` holds and host memory lacks is saved from now on behind the request that drops
    /// it. Nothing is copied yet.
    // TODO(rusty-bends-overhaul): a share has one prompt behind at most, and it is in host memory whole or
    // given up before the next one takes its place.
    pub(super) fn leave_behind(&mut self, table: &PrefixCache) {
        debug_assert!(self.behind.is_none() && self.may_wait);
        self.unsaved = false;
        self.partial = None;
        let (held, images, kept) = table.open();
        let tile = self.rows.tile();
        let Some(&(upto, _)) = kept.last() else { return };
        if !hc_save_ok(upto, tile, held.len() as u64, self.rows.tiles()) {
            return;
        }
        let cache = Arc::clone(&self.cache);
        let mut store = cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.forget_gone(&store);
        let tiles_kept: Vec<u64> = kept.iter().map(|s| s.0).collect();
        let cap = table.slot_count();
        if let Some(target) = store.open_save(self.id, tile, self.rows.tile_bytes(), held, images, upto, &tiles_kept, cap, self.state_bytes, 0) {
            let entry = target.entry;
            self.note_write(entry);
            if let Some(iv) = self.clean.get_mut(&entry) {
                *iv = (hc_clean_lo(iv.0, iv.1, target.have_tiles, u64::MAX), hc_clean_hi(iv.0, iv.1, target.have_tiles, u64::MAX));
            }
            let due = crate::cache_ram::states_due(&store.states_of(entry), &tiles_kept, upto, cap);
            // (without what is to come, its next turn goes on from the position below it that is there)
            let from = due.iter().min().and_then(|&first| store.states_of(entry).into_iter().filter(|&k| k < first).max());
            let again = pc_boundary(upto, tile) - pc_boundary(from.unwrap_or(0), tile);
            let must = due.iter().copied().filter(|&k| !store.is_extra(entry, k, upto)).collect();
            store.fill(entry);
            self.behind = Some(Behind {
                must,
                spare: None,
                entry,
                tiles: target.have_tiles,
                upto,
                left: kept.into_iter().filter(|s| due.contains(&s.0)).collect(),
                cap,
                parts: [None, None],
                bytes: 0,
                ms: 0.0,
                again,
                waited_s: 0.0,
                moved: Default::default(),
            });
            self.end_behind(&mut store, false);
        } else if self.verbose {
            crate::log_behind!("[cache-ram] a prompt of {} rows is not saved: host memory has no room for it", pc_boundary(upto, tile));
        }
        store.settle();
        cache.publish(&store);
    }

    /// Whether host memory still lacks some of a prompt that a request may write over.
    pub(crate) fn has_behind(&self) -> bool {
        self.behind.is_some()
    }

    /// Before the card writes what `goal` names, or while nothing waits, until `stop`: copies that much
    /// of the prompt behind. What the copies of one goal cost counts for the running request.
    pub(crate) fn save_behind(&mut self, copier: &mut dyn Copier, goal: Goal, stop: &mut dyn FnMut() -> bool) -> Result<(), String> {
        if self.behind.as_ref().and_then(|b| b.next(goal)).is_none() {
            return Ok(());
        }
        let cache = Arc::clone(&self.cache);
        let mut store = cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ran = self.copy_behind(&mut store, copier, goal, stop);
        // (also when a copy failed: the prompt is given up then)
        if self.behind.is_none() {
            store.settle();
            cache.publish(&store);
        }
        ran
    }

    /// The same with the store at hand.
    /// Requests wait for it no longer than reading its rows again takes: then the prompt is given up.
    // TODO(rusty-bends-overhaul): behind a call for tiles or a slot, host memory holds those rows and that
    // state, or the prompt is given up: nothing is copied from the card after it was written over.
    // TODO(rusty-bends-overhaul): no copy of a prompt begins once requests have waited `again` rows' reading for it.
    pub(super) fn copy_behind(&mut self, store: &mut HostCache, copier: &mut dyn Copier, goal: Goal, stop: &mut dyn FnMut() -> bool) -> Result<(), String> {
        let (t0, mut copied) = (Instant::now(), 0);
        let forced = matches!(goal, Goal::Tiles(_) | Goal::Slot(_));
        let waits = forced || matches!(goal, Goal::From(..) | Goal::Must(u64::MAX));
        let most_s = self.behind.as_ref().filter(|_| waits).and_then(|b| Some(self.reading_s(b.again)? - b.waited_s));
        let (clock, began) = (self.clock, (self.clock)());
        let late = || most_s.is_some_and(|most| clock() - began >= most);
        let ran = loop {
            let Some(what) = self.behind.as_ref().and_then(|b| b.next(goal)) else { break Ok(()) };
            if late() {
                store.stats_mut().late_saves += 1;
                self.give_up(store, "reading it again is as fast as waiting for it longer");
                break Ok(());
            }
            let room = match goal {
                Goal::Rest(most) | Goal::Must(most) if copied >= most || stop() => break Ok(()),
                Goal::Rest(most) | Goal::Must(most) => (most - copied, copied == 0),
                _ => (u64::MAX, true),
            };
            let mut never = || late();
            let mut either = || late() || stop();
            let stop: &mut dyn FnMut() -> bool = if forced { &mut never } else { &mut either };
            // (whole tiles in one copy, where more than one may be copied)
            let (tile_bytes, upto) = (self.rows.tile_bytes().max(1), self.behind.as_ref().map_or(0, |b| b.upto));
            let last = match goal {
                Goal::Tiles(n) | Goal::From(n, _) => n.min(upto),
                _ => upto,
            };
            let tiles = last.saturating_sub(what.1).min(room.0.min(BATCH) / tile_bytes);
            let begun = self.behind.as_ref().is_some_and(|b| b.parts[0].is_some());
            let copied_now = if !what.0 && tiles > 1 && !begun { self.copy_tiles(store, copier, tiles, stop) } else { self.copy_part(store, copier, what, room, stop) };
            match copied_now {
                Ok(Some(bytes)) => copied += bytes,
                Ok(None) if late() => {}
                Ok(None) => break Ok(()),
                Err(e) => break Err(e),
            }
        };
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if forced {
            self.last.save_ms += ms;
            self.last.save_bytes += copied;
        }
        if let Some(b) = &mut self.behind {
            (b.bytes, b.ms) = (b.bytes + copied, b.ms + ms);
            b.waited_s += if waits { clock() - began } else { 0.0 };
        }
        self.end_behind(store, ran.is_err());
        ran
    }

    /// Copies the next `tiles` tiles in one go, or as many as `stop` and the room in host memory allow (`None`:
    /// `stop` came first). Each goes to its entry; one that came in part goes on in the next call.
    // TODO(rusty-bends-overhaul): tiles go to the entry in order, each once and whole, and every other block
    // is given back.
    fn copy_tiles(&mut self, store: &mut HostCache, copier: &mut dyn Copier, tiles: u64, stop: &mut dyn FnMut() -> bool) -> Result<Option<u64>, String> {
        let Some((entry, from)) = self.behind.as_ref().map(|b| (b.entry, b.tiles)) else { return Ok(None) };
        if store.filling(entry) != Some(from) {
            self.give_up(store, "it left host memory meanwhile");
            return Ok(Some(0));
        }
        let mut blocks: Vec<Block> = (0..tiles).map_while(|_| store.take_for(entry, self.rows.tile_bytes(), false)).collect();
        if blocks.is_empty() {
            self.give_up(store, "host memory has no room for the rest");
            return Ok(Some(0));
        }
        let mut pieces = Vec::new();
        let listed = blocks.iter_mut().zip(from..).try_for_each(|(b, t)| self.rows.tile_pieces(t, b.as_mut_slice().as_mut_ptr(), &mut pieces));
        let (done, st, sums) = match listed.and_then(|()| copier.to_host(&pieces, stop)) {
            Ok(copied) => copied,
            Err(e) => {
                blocks.into_iter().for_each(|b| store.give_back(b));
                return Err(e);
            }
        };
        let each = self.rows.pieces_per_tile();
        for (i, (block, at)) in blocks.into_iter().zip(from..).enumerate() {
            let first = i * each;
            let Some(b) = self.behind.as_mut() else {
                store.give_back(block);
                continue;
            };
            if done >= first + each {
                if store.put_filled(entry, at, false, block, block_sum(&sums, first, each)) {
                    b.tiles += 1;
                } else {
                    self.give_up(store, "it left host memory meanwhile");
                }
            } else if done > first {
                b.parts[0] = Some(Part { at, block, done: done - first, sums: sums[first..done].to_vec() });
            } else {
                store.give_back(block);
            }
        }
        if let Some(b) = &mut self.behind {
            note(&mut b.moved, &st);
        }
        Ok((done > 0).then_some(st.bytes))
    }

    /// Copies up to `room` bytes of one tile or state, a piece at least if this is the `first` of a slice
    /// (`None`: the next piece is for another slice, or `stop` came first). It goes to its entry once it is whole.
    /// An entry that has gone, or no room for it, gives the prompt up.
    // TODO(rusty-bends-overhaul): a slice is as many bytes as it was given at most, or one piece.
    fn copy_part(&mut self, store: &mut HostCache, copier: &mut dyn Copier, (state, at, slot): (bool, u64, usize), (room, first): (u64, bool), stop: &mut dyn FnMut() -> bool) -> Result<Option<u64>, String> {
        let Some(b) = &mut self.behind else { return Ok(None) };
        let bytes = if state { self.state_bytes } else { self.rows.tile_bytes() };
        let place = &mut b.parts[usize::from(state)];
        if let Some(p) = place.take_if(|p| p.at != at) {
            store.give_back(p.block);
        }
        if store.filling(b.entry) != Some(b.tiles) {
            self.give_up(store, "it left host memory meanwhile");
            return Ok(Some(0));
        }
        if place.is_none() {
            let extra = state && store.is_extra(b.entry, at, b.upto);
            match store.take_for(b.entry, bytes, extra) {
                Some(block) => *place = Some(Part { at, block, done: 0, sums: Sums::new() }),
                None if extra => {
                    b.left.retain(|s| s.0 != at);
                    store.stats_mut().dropped_states += 1;
                    return Ok(Some(0));
                }
                None => {
                    self.give_up(store, "host memory has no room for the rest");
                    return Ok(Some(0));
                }
            }
        }
        let part = place.as_mut().expect("a part");
        let to = part.block.as_mut_slice().as_mut_ptr();
        let pieces = if state {
            range_pieces(&self.slots[slot], to, bytes)?
        } else {
            let mut pieces = Vec::new();
            self.rows.tile_pieces(at, to, &mut pieces)?;
            pieces
        };
        let mut sum = 0u64;
        let some = pieces[part.done..].iter().take_while(|p| {
            sum = sum.saturating_add(p.len as u64);
            sum <= room
        });
        let n = some.count().max(usize::from(first)).min(pieces.len() - part.done);
        if n == 0 && part.done < pieces.len() {
            return Ok(None);
        }
        let (done, st, sums) = copier.to_host(&pieces[part.done..part.done + n], stop)?;
        part.sums.extend(sums.into_iter().take(done));
        part.done += done;
        note(&mut b.moved, &st);
        if part.done == pieces.len() {
            let Some(Part { block, sums, .. }) = place.take() else { return Ok(Some(st.bytes)) };
            if !store.put_filled(b.entry, at, state, block, block_sum(&sums, 0, pieces.len())) {
                self.give_up(store, "it left host memory meanwhile");
            } else if state {
                b.left.retain(|s| s.0 != at);
            } else {
                b.tiles += 1;
            }
        } else if done == 0 {
            return Ok(None);
        }
        Ok(Some(st.bytes))
    }

    /// Nothing is left to copy, or the last copy `failed`: the entry is one like any other.
    fn end_behind(&mut self, store: &mut HostCache, failed: bool) {
        if failed {
            return self.give_up(store, "a copy from the card failed");
        }
        let Some(b) = self.behind.take_if(|b| b.tiles >= b.upto && b.left.is_empty()) else { return };
        self.note_rate(true, &b.moved);
        b.parts.into_iter().flatten().for_each(|p| store.give_back(p.block));
        store.filled(b.entry, b.cap, b.upto);
        if b.bytes == 0 {
            return;
        }
        let s = store.stats_mut();
        (s.saves, s.save_bytes, s.save_s) = (s.saves + 1, s.save_bytes + b.bytes, s.save_s + b.ms / 1e3);
        if self.verbose {
            crate::log_behind!(
                "[cache-ram] saved into entry {} behind a request: {} rows, {} kept position(s); {:.1} MiB copied in {:.1} ms in all ({} reads of the card, {:.0} ms of thread time for checksums); the cache holds {:.2} of {:.2} GiB",
                b.entry,
                pc_boundary(store.tiles_of(b.entry), self.rows.tile()),
                store.states_of(b.entry).len(),
                b.bytes as f64 / (1u64 << 20) as f64,
                b.ms,
                b.moved.commands,
                b.moved.sum_s * 1e3,
                store.held_bytes() as f64 / (1u64 << 30) as f64,
                store.budget_bytes() as f64 / (1u64 << 30) as f64,
            );
        }
    }

    /// The rest of the prompt behind will not come: what host memory holds of it whole stays.
    pub(super) fn give_up(&mut self, store: &mut HostCache, why: &str) {
        let Some(b) = self.behind.take() else { return };
        self.note_rate(true, &b.moved);
        b.parts.into_iter().flatten().for_each(|p| store.give_back(p.block));
        store.filled(b.entry, b.cap, b.upto);
        if self.verbose {
            crate::log_behind!("[cache-ram] entry {}: the save behind a request ended at row {} of {}: {why}", b.entry, pc_boundary(b.tiles, self.rows.tile()), pc_boundary(b.upto, self.rows.tile()));
        }
    }

    /// Whether something of a prompt behind is left that its conversation cannot do without.
    pub(super) fn behind_must(&self) -> bool {
        self.behind.as_ref().is_some_and(|b| b.next(Goal::Must(0)).is_some())
    }

    /// The bytes of that.
    pub(super) fn behind_rest(&self) -> u64 {
        self.behind.as_ref().map_or(0, |b| {
            let states = b.left.iter().filter(|s| b.must.contains(&s.0)).count() as u64;
            hc_new_tiles(b.upto, b.tiles).saturating_mul(self.rows.tile_bytes()).saturating_add(states * self.state_bytes)
        })
    }

    /// Another prompt is to take the place of the one behind: what its conversation cannot do without goes to
    /// host memory now, and the other positions, which had not come by then, are given up.
    // TODO(rusty-bends-overhaul): afterwards nothing is behind, and the entry has the prompt's last position,
    // or the save was given up.
    pub(super) fn end_with_must(&mut self, copier: &mut dyn Copier) -> Result<(), String> {
        self.save_behind(copier, Goal::Must(u64::MAX), &mut || false)?;
        self.drop_left(|_| true);
        if self.behind.is_some() {
            debug_assert!(false, "something of it is still to come");
            self.drop_behind();
        }
        Ok(())
    }

    /// Gives up the positions in the slots `which` names, except those the conversation cannot do without.
    // TODO(rusty-bends-overhaul): no state is given up that its conversation cannot do without.
    fn drop_left(&mut self, which: impl Fn(usize) -> bool) {
        let Some(b) = &mut self.behind else { return };
        let (entry, before) = (b.entry, b.left.len());
        b.left.retain(|s| b.must.contains(&s.0) || !which(s.1));
        let gone = before - b.left.len();
        if gone == 0 {
            return;
        }
        let cache = Arc::clone(&self.cache);
        let mut store = cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        store.stats_mut().dropped_states += gone as u64;
        if self.verbose {
            crate::log_behind!("[cache-ram] entry {entry}: {gone} older kept position(s) given up, their place on the card is needed before they were copied ({} in all)", store.stats().dropped_states);
        }
        self.end_behind(&mut store, false);
        store.settle();
        cache.publish(&store);
    }

    /// When a prompt behind still needs every slot of `mine`, those the running request may write to, that
    /// request may have the one of a position the conversation can do without: the one closest behind another,
    /// so that a chat edited there reads the fewest rows again.
    // TODO(rusty-bends-overhaul): no position the conversation needs is ever the spare one, and the rows
    // between it and the position before it are the fewest of all that may be.
    pub(crate) fn spare_one(&mut self, mine: &[usize]) {
        if let Some(b) = &mut self.behind {
            let all = mine.iter().all(|m| b.left.iter().any(|s| s.1 == *m));
            let before = std::iter::once(0).chain(b.left.iter().map(|s| s.0));
            let may = b.left.iter().zip(before).filter(|(s, _)| all && mine.contains(&s.1) && !b.must.contains(&s.0));
            b.spare = may.min_by_key(|(s, before)| s.0 - before).map(|(s, _)| s.1);
        }
    }

    /// That request has ended: what it did not write to is no longer to be given up.
    pub(super) fn end_spare(&mut self) {
        if let Some(b) = &mut self.behind {
            b.spare = None;
        }
    }

    /// Before the card writes to slot `slot`: the state there goes to host memory first if a prompt behind
    /// lacks it, or is given up if it is the one of [`Self::spare_one`].
    pub(crate) fn before_slot(&mut self, copier: &mut dyn Copier, slot: usize) -> Result<(), String> {
        if self.behind.as_ref().is_some_and(|b| b.spare == Some(slot)) {
            self.drop_left(|s| s == slot);
        }
        self.save_behind(copier, Goal::Slot(slot), &mut || false)
    }

    /// The rows on the card are no longer known: nothing more of the prompt behind can be copied.
    pub(super) fn drop_behind(&mut self) {
        if self.behind.is_some() {
            let cache = Arc::clone(&self.cache);
            let mut store = cache.inner.lock().unwrap_or_else(|e| e.into_inner());
            self.give_up(&mut store, "the lane starts over");
            store.settle();
            cache.publish(&store);
        }
    }

    /// Whether slot `slot` holds a state such a prompt lacks.
    pub(crate) fn behind_needs(&self, slot: usize) -> bool {
        self.behind.as_ref().is_some_and(|b| b.spare != Some(slot) && b.left.iter().any(|s| s.1 == slot))
    }

    /// How many older states a request that reads `rows` rows may wait for.
    pub(crate) fn quick_states(&self, rows: u64) -> u64 {
        let quick = |n: &u64| copies_within(QUICK_STATES, (n + 1).saturating_mul(self.state_bytes), rows, &self.rates);
        (0..self.slots.len() as u64).take_while(quick).count() as u64
    }

    /// The position a request with this prompt waits for until it is in host memory, as whole tiles, and the
    /// slot of its state if that has not come: one it can go on from, past the `offer` rows it has without it
    /// and past what host memory offers already, when that copy takes less time than reading the rows between.
    // TODO(rusty-bends-overhaul): a request no position of it serves never waits for the save of another.
    pub(super) fn behind_serves(&self, prompt: &[i32], images: &[ImageId], offer: u64) -> Option<(u64, Option<usize>)> {
        let b = self.behind.as_ref()?;
        let tile = self.rows.tile();
        let store = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        let (rows, upto) = (store.shares(b.entry, prompt, images), pc_boundary(b.upto, tile));
        let there = store.states_of(b.entry).into_iter().map(|k| (k, None));
        let positions = there.chain(b.left.iter().map(|s| (s.0, Some(s.1))));
        let best = positions.filter(|p| hc_resume_valid(pc_boundary(p.0, tile), rows, prompt.len() as u64, tile, upto)).max_by_key(|p| p.0)?;
        let offer = offer.max(store.find(self.id, tile, prompt, images, true, true).map_or(0, |f| f.pos));
        // (host memory may hold more tiles of a longer prompt than this position needs)
        let bytes = hc_new_tiles(best.0, b.tiles) * self.rows.tile_bytes() + if best.1.is_some() { self.state_bytes } else { 0 };
        let more = pc_boundary(best.0, tile).saturating_sub(offer);
        (more > 0 && hc_copy_wins(bytes, self.rates.to_host, more, self.rates.prefill_rows)).then_some(best)
    }

    /// Copies what a request with this prompt waits for of the prompt behind, if there is such a position.
    pub(crate) fn save_for(&mut self, copier: &mut dyn Copier, prompt: &[i32], images: &[ImageId], offer: u64) -> Result<(), String> {
        let Some((tiles, slot)) = self.behind_serves(prompt, images, offer) else { return Ok(()) };
        self.save_behind(copier, Goal::From(tiles, slot), &mut || false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever a step and a slice take, the slices take two hundredths of the steps' time.
    #[test]
    fn the_rest_of_a_save_takes_a_small_share_of_the_steps() {
        for (step, slice) in [(20, 3), (5, 3), (400, 3), (20, 90), (1, 1)] {
            let (mut share, mut steps, mut slices) = (Share::default(), 0, 0);
            for _ in 0..20_000 {
                steps += step;
                if share.due(Duration::from_millis(step)).is_some() {
                    share.took(Duration::from_millis(slice));
                    slices += slice;
                }
                assert!(slices as f64 <= steps as f64 * 0.02 + slice as f64, "{step} {slice}: {slices} of {steps}");
            }
            let most = (steps as f64 * 0.02).min(20_000.0 * slice as f64);
            assert!(slices as f64 > most * 0.9 - slice as f64, "{step} {slice}: {slices} of {steps}");
        }
    }
}
