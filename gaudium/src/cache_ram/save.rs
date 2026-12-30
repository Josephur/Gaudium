//! Lookup, restore (`begin_read`/`end_read`), and save (`open_save`, row/state/ring commit,
//! trimming, and abort) operations on [`HostCache`].

use crate::engine::qwen3::prefix_cache::{shared_rows, ImageId};
use crate::verified::{
    hc_abort, hc_begin_read, hc_begin_write, hc_continue_pick, hc_copy_whole, hc_end_write,
    hc_may_read, hc_may_restore, hc_pins, hc_read_done, hc_readable, hc_resumable,
    hc_resume_better, hc_resume_valid, hc_ring_cover_after_cut, hc_ring_due, hc_ring_serves,
    hc_room, hc_save_need, hc_shared_tiles, hc_state_kept, hc_state_leaves_first,
    hc_state_may_leave, hc_state_survives_cut, hc_states_over, hc_take_now, hc_tiles, hc_truncate,
    pc_boundary, HcEntry, HcRoom,
};

use super::entry::{states_due, Entry, Found, ReadView, RingImage, SaveTarget, Seg};
use super::{EngineId, HostCache, HostSource};

impl HostCache {
    // ---- lookup ----

    /// The entry and kept position a request can resume from: among the positions the entries
    /// of this engine offer for the prompt, the one the verified order prefers
    /// (`hc_resume_better`: the furthest, and among equals the entry used more recently).
    pub fn find(
        &self,
        engine: EngineId,
        tile: u64,
        prompt: &[i32],
        images: &[ImageId],
        wanted: bool,
        supported: bool,
    ) -> Option<Found> {
        let p = prompt.len() as u64;
        let mut best: Option<(Found, u64)> = None;
        for (&id, e) in &self.entries {
            let same = e.engine == engine && e.tile == tile;
            if !hc_may_restore(wanted, supported, same, hc_readable(e.life)) {
                continue;
            }
            let (lcp, cap) = shared_rows(prompt, images, &e.tokens, &e.images);
            let saved_rows = pc_boundary(hc_tiles(e.life), tile);
            for &(k, _) in &e.states {
                let pos = pc_boundary(k, tile);
                if !hc_resume_valid(pos, cap, p, tile, saved_rows) {
                    continue;
                }
                if best.is_none_or(|(f, used)| hc_resume_better(pos, e.used, f.pos, used)) {
                    best = Some((
                        Found {
                            entry: id,
                            tiles: k,
                            pos,
                            lcp,
                            cap,
                        },
                        e.used,
                    ));
                }
            }
        }
        best.map(|(f, _)| f)
    }

    /// Does entry `id` hold a drafter ring image?
    pub fn has_ring(&self, id: u64) -> bool {
        self.entries.get(&id).is_some_and(|e| e.ring.is_some())
    }

    /// Whole tiles the ring image of entry `id` stands for (`None`: it has no image).
    pub fn ring_tiles(&self, id: u64) -> Option<u64> {
        self.entries
            .get(&id)
            .and_then(|e| e.ring.as_ref())
            .map(|r| r.tiles)
    }

    /// Whole tiles of the last kept position of entry `id` (0: it keeps none).
    pub fn last_state_of(&self, id: u64) -> u64 {
        self.entries
            .get(&id)
            .and_then(|e| e.states.last())
            .map_or(0, |(k, _)| *k)
    }

    /// Does entry `id` hold a ring image that serves a resume after `tiles` whole tiles?
    pub fn ring_serves(&self, id: u64, tiles: u64) -> bool {
        self.entries
            .get(&id)
            .and_then(|e| e.ring.as_ref())
            .is_some_and(|r| hc_ring_serves(r.tiles, tiles))
    }

    // ---- restore ----

    /// A restore starts to read entry `id` up to the state after `tiles` whole tiles.
    pub fn begin_read(&mut self, id: u64, tiles: u64) -> Option<ReadView> {
        self.tick += 1;
        let tick = self.tick;
        let e = self.entries.get_mut(&id)?;
        if !hc_may_read(e.life, tiles) {
            return None;
        }
        let state = &e.states.iter().find(|(k, _)| *k == tiles)?.1;
        let (state, state_sum) = (state.map.as_ptr(), state.sum);
        e.life = hc_begin_read(e.life);
        e.used = tick;
        let rows = pc_boundary(tiles, e.tile) as usize;
        Some(ReadView {
            rows: e.rows[..tiles as usize]
                .iter()
                .map(|s| s.map.as_ptr())
                .collect(),
            state,
            row_sums: e.rows[..tiles as usize].iter().map(|s| s.sum).collect(),
            state_sum,
            ring_sum: e.ring.as_ref().and_then(|r| r.seg.sum),
            ring: e
                .ring
                .as_ref()
                .filter(|r| hc_ring_serves(r.tiles, tiles))
                .map(|r| (r.seg.map.as_ptr(), r.from)),
            tokens: e.tokens[..rows.min(e.tokens.len())].to_vec(),
            images: e
                .images
                .iter()
                .copied()
                .filter(|im| im.start < rows as u64)
                .collect(),
        })
    }

    /// The restore ended. A copy that failed leaves nothing of the entry to read later.
    pub fn end_read(&mut self, id: u64, ok: bool) {
        let Some(e) = self.entries.get_mut(&id) else {
            return;
        };
        e.life = hc_read_done(e.life, ok);
        if !hc_readable(e.life) {
            self.remove(id);
        }
    }

    // ---- save ----

    /// Chooses the entry a save of the prompt `held` writes into: the entry of this engine that
    /// the prompt continues (`hc_continue_pick`; it is cut to the tiles they share), else a new
    /// one. The save is to reach `upto_tiles` whole tiles and the state at the positions `kept`
    /// (whole tiles each; the entry keeps at most `state_cap` positions), with segments of
    /// `tile_bytes`, `state_bytes` and `ring_bytes` (0: no drafter rings). It is charged for what it adds to the entry and for nothing the
    /// entry keeps (`hc_save_need`). `None`: that has no room even with every other entry
    /// gone, and nothing was changed.
    #[allow(clippy::too_many_arguments)]
    pub fn open_save(
        &mut self,
        engine: EngineId,
        tile: u64,
        tile_bytes: u64,
        held: &[i32],
        images: &[ImageId],
        upto_tiles: u64,
        kept: &[u64],
        state_cap: u64,
        state_bytes: u64,
        ring_bytes: u64,
    ) -> Option<SaveTarget> {
        // the entry this prompt continues: the one it shares the most whole tiles with
        // (`have`: those tiles, 0 while there is none), but none a file is still coming into
        // TODO(rusty-bends-overhaul): the tokens of an incoming entry never change.
        let mut cont: Option<u64> = None;
        let mut have = 0u64;
        for (&id, e) in &self.entries {
            let (_, cap) = shared_rows(held, images, &e.tokens, &e.images);
            let tiles = hc_tiles(e.life);
            let common = hc_shared_tiles(cap, tile, tiles);
            let same = e.engine == engine && e.tile == tile && !e.incoming;
            if hc_continue_pick(same, hc_readable(e.life), common, tiles, have) {
                cont = Some(id);
                have = common;
            }
        }
        // what the cut gives back, and what the entry keeps of what the save is to reach
        let entry = cont.map(|id| &self.entries[&id]);
        let cut_bytes = entry.map_or(0, |e| {
            e.rows[(have as usize).min(e.rows.len())..]
                .iter()
                .map(Seg::charged)
                .sum::<u64>()
                + e.states
                    .iter()
                    .filter(|(k, _)| !hc_state_survives_cut(*k, have))
                    .map(|(_, s)| s.charged())
                    .sum::<u64>()
        });
        // the states the entry keeps through the cut, and the kept positions the save does
        // not copy (it holds them, or they would leave again at once: `states_due`)
        let have_states: Vec<u64> = entry.map_or_else(Vec::new, |e| {
            e.states
                .iter()
                .map(|(k, _)| *k)
                .filter(|&k| hc_state_survives_cut(k, have))
                .collect()
        });
        // (only the last one must have room: the others are saved where there is some, `begin_extra`)
        let due = states_due(&have_states, kept, upto_tiles, state_cap);
        let held_states = kept
            .iter()
            .filter(|k| **k != upto_tiles || !due.contains(k))
            .count() as u64;
        // The tiles the entry's ring image still stands for once the entry is cut: a new image
        // is copied, and charged, when that falls short of the save's last kept position
        // (`hc_ring_due`, the rule the save itself goes by).
        let image_tiles = entry
            .and_then(|e| e.ring.as_ref())
            .map(|r| hc_ring_cover_after_cut(r.tiles, have));
        let n_kept = kept.len() as u64;
        let need = hc_save_need(
            upto_tiles,
            have,
            Self::charge_of(tile_bytes),
            n_kept,
            held_states,
            Self::charge_of(state_bytes),
            hc_ring_due(
                ring_bytes,
                true,
                image_tiles.is_some(),
                image_tiles.unwrap_or(0),
                upto_tiles,
            ),
            Self::charge_of(ring_bytes),
        );
        let target = cont;
        // Everything the cut gives back counts here: a segment of it is taken again, or goes
        // back to the system before fresh memory is mapped (`make_room`).
        let free = hc_take_now(
            self.ledger.free().saturating_add(cut_bytes),
            self.host_now(),
            cut_bytes.saturating_add(self.spare_bytes()),
        );
        if hc_room(need, free, self.evictable(target)) == HcRoom::HcRefuse {
            self.stats.refused += 1;
            if self.verbose {
                let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
                crate::log_behind!(
                    "[cache-ram] not saved: a prefix of {} rows needs {:.2} GiB more; the budget is {:.2} GiB with {:.2} GiB in entries that cannot leave now{}",
                    pc_boundary(upto_tiles, tile),
                    gib(need),
                    gib(self.ledger.capacity()),
                    gib(self.ledger.allocated().saturating_sub(self.evictable(target))),
                    match self.host {
                        HostSource::Unasked => String::new(),
                        _ => format!(
                            ", and the host has {:.2} GiB available",
                            gib(self.host_now())
                        ),
                    },
                );
            }
            return None;
        }
        self.tick += 1;
        let tick = self.tick;
        let id = match cont {
            Some(id) => {
                let e = self.entries.get_mut(&id).expect("entry");
                e.life = hc_truncate(e.life, have);
                let keep = hc_tiles(e.life);
                let mut gone: Vec<Seg> =
                    e.rows.drain((keep as usize).min(e.rows.len())..).collect();
                let (stay, cut): (Vec<_>, Vec<_>) = e
                    .states
                    .drain(..)
                    .partition(|(k, _)| hc_state_survives_cut(*k, keep));
                e.states = stay;
                gone.extend(cut.into_iter().map(|(_, s)| s));
                if let Some(r) = e.ring.as_mut() {
                    r.tiles = hc_ring_cover_after_cut(r.tiles, keep);
                }
                // (a save that goes on with the same prompt is no new turn)
                let last = e.states.last().map_or(0, |s| s.0);
                e.turn = if e.tokens == held {
                    e.turn.min(keep)
                } else {
                    last
                };
                e.tokens = held.to_vec();
                e.images = images.to_vec();
                e.used = tick;
                for s in gone {
                    self.release(s);
                }
                id
            }
            None => {
                self.next_id += 1;
                self.entries.insert(
                    self.next_id,
                    Entry {
                        engine,
                        life: HcEntry::HcVacant,
                        tile,
                        tokens: held.to_vec(),
                        images: images.to_vec(),
                        rows: Vec::new(),
                        states: Vec::new(),
                        turn: 0,
                        ring: None,
                        pending: None,
                        used: tick,
                        incoming: false,
                    },
                );
                self.next_id
            }
        };
        let e = &self.entries[&id];
        Some(SaveTarget {
            entry: id,
            have_tiles: hc_tiles(e.life),
            have_states: e.states.iter().map(|(k, _)| *k).collect(),
        })
    }

    /// A save starts to copy the rows of the next `n` tiles into entry `id`: their segments,
    /// in tile order. `None`: no room (nothing was changed).
    pub fn begin_rows(&mut self, id: u64, n: u64, tile_bytes: u64) -> Option<Vec<*mut u8>> {
        if !self.entries.contains_key(&id) {
            return None;
        }
        let mut leave = self.make_room(Some(id), Self::charge_of(tile_bytes), n, false)?;
        let mut segs = Vec::with_capacity(n as usize);
        for _ in 0..n {
            match self.alloc(tile_bytes, &mut leave) {
                Some(s) => segs.push(s),
                None => {
                    // nothing was written to these yet
                    for s in segs {
                        self.discard(s);
                    }
                    return None;
                }
            }
        }
        let e = self.entries.get_mut(&id).expect("entry");
        let have = hc_tiles(e.life);
        e.life = hc_begin_write(e.life, have.saturating_add(n));
        let ptrs = segs.iter_mut().map(|s| s.map.as_mut_ptr()).collect();
        e.rows.extend(segs);
        Some(ptrs)
    }

    /// The copy of rows ended with `done_tiles` whole tiles of the entry complete in host
    /// memory (counted from tile 0): the entry holds those, and the segments of the others go.
    /// Returns the tiles it holds now.
    pub fn end_rows(&mut self, id: u64, done_tiles: u64) -> u64 {
        let Some(e) = self.entries.get_mut(&id) else {
            return 0;
        };
        e.life = hc_end_write(e.life, done_tiles);
        let keep = hc_tiles(e.life);
        let gone: Vec<Seg> = e.rows.drain((keep as usize).min(e.rows.len())..).collect();
        let empty = !hc_readable(e.life);
        // the tiles the copy did not finish
        for s in gone {
            self.discard(s);
        }
        if empty {
            self.remove(id);
        }
        keep
    }

    /// The checksums of the rows of entry `id` from tile `from` on, taken as they were copied.
    // TODO(rusty-bends-overhaul): a block has the checksum of its own copy, or none.
    pub fn sum_rows(&mut self, id: u64, from: u64, sums: impl Iterator<Item = Option<u64>>) {
        if let Some(e) = self.entries.get_mut(&id) {
            e.rows
                .iter_mut()
                .skip(from as usize)
                .zip(sums)
                .for_each(|(s, sum)| s.sum = sum);
        }
    }

    /// The checksum of the piece the save copies now (before [`Self::end_state`] or
    /// [`Self::end_ring`] takes it).
    pub fn sum_piece(&mut self, id: u64, sum: Option<u64>) {
        if let Some(s) = self.entries.get_mut(&id).and_then(|e| e.pending.as_mut()) {
            s.sum = sum;
        }
    }

    /// A save starts to copy one more piece of entry `id` (a state, or the ring image) of
    /// `bytes`: where it goes. `None`: no room.
    pub fn begin_piece(&mut self, id: u64, bytes: u64) -> Option<*mut u8> {
        self.begin_one(id, bytes, false)
    }

    /// The same for the state of a kept position the conversation can do without: no other one leaves
    /// for it.
    pub fn begin_extra(&mut self, id: u64, bytes: u64) -> Option<*mut u8> {
        self.begin_one(id, bytes, true)
    }

    fn begin_one(&mut self, id: u64, bytes: u64, extra: bool) -> Option<*mut u8> {
        if !self.entries.contains_key(&id) {
            return None;
        }
        let mut leave = self.make_room(Some(id), Self::charge_of(bytes), 1, extra)?;
        let mut seg = self.alloc(bytes, &mut leave)?;
        let ptr = seg.map.as_mut_ptr();
        let e = self.entries.get_mut(&id).expect("entry");
        if let Some(old) = e.pending.replace(seg) {
            let _ = self.ledger.free_blocks(old.charged());
        }
        let e = self.entries.get_mut(&id).expect("entry");
        e.life = hc_begin_write(e.life, hc_tiles(e.life));
        Some(ptr)
    }

    /// The copy of a state ended with `done` of its `all` pieces in host memory. The entry
    /// holds the state after `tiles` whole tiles from now on (replacing one it had for that
    /// position) when the verified `hc_state_kept` says so: a whole copy, at a position inside
    /// its rows. Returns whether it does.
    pub fn end_state(&mut self, id: u64, tiles: u64, done: u64, all: u64) -> bool {
        let Some(e) = self.entries.get_mut(&id) else {
            return false;
        };
        e.life = hc_end_write(e.life, hc_tiles(e.life));
        let mut gone: Vec<Seg> = Vec::new();
        let mut unfinished: Option<Seg> = None;
        let mut kept = false;
        if let Some(seg) = e.pending.take() {
            kept = hc_state_kept(done, all, tiles, hc_tiles(e.life));
            if kept {
                if let Some(i) = e.states.iter().position(|(k, _)| *k == tiles) {
                    gone.push(e.states.remove(i).1);
                }
                let at = e.states.partition_point(|(k, _)| *k < tiles);
                e.states.insert(at, (tiles, seg));
            } else {
                unfinished = Some(seg);
            }
        }
        for s in gone {
            self.release(s);
        }
        if let Some(s) = unfinished {
            self.discard(s);
        }
        kept
    }

    /// The copy of the ring image ended with `done` of its `all` pieces in host memory. A whole
    /// copy (`hc_copy_whole`) is the entry's image from now on, valid from position `from` for
    /// the tiles the entry holds now. Any other is dropped and leaves the image the entry had,
    /// which goes on serving the tiles it was taken with. Returns whether the image was taken.
    pub fn end_ring(&mut self, id: u64, from: u64, done: u64, all: u64) -> bool {
        let Some(e) = self.entries.get_mut(&id) else {
            return false;
        };
        e.life = hc_end_write(e.life, hc_tiles(e.life));
        let mut gone: Vec<Seg> = Vec::new();
        let mut unfinished: Option<Seg> = None;
        let mut whole = false;
        if let Some(seg) = e.pending.take() {
            whole = hc_copy_whole(done, all);
            if whole {
                let tiles = hc_tiles(e.life);
                gone.extend(
                    e.ring
                        .replace(RingImage { seg, from, tiles })
                        .map(|r| r.seg),
                );
            } else {
                unfinished = Some(seg);
            }
        }
        for s in gone {
            self.release(s);
        }
        if let Some(s) = unfinished {
            self.discard(s);
        }
        whole
    }

    /// Drops the kept positions of entry `id` beyond `cap`, the ones nearest the start of the
    /// prompt first. Never the one after `keep_tiles` whole tiles (`hc_state_may_leave`), and none while
    /// a copy reads the entry: the next save into it drops them.
    // TODO(rusty-bends-overhaul): the memory of a state is never given back while a restore reads it.
    pub fn trim_states(&mut self, id: u64, cap: u64, keep_tiles: u64) {
        let Some(e) = self.entries.get_mut(&id).filter(|e| hc_pins(e.life) == 0) else {
            return;
        };
        let mut gone: Vec<Seg> = Vec::new();
        while hc_states_over(e.states.len() as u64, cap) {
            let mut first: Option<usize> = None;
            for (i, (k, _)) in e.states.iter().enumerate() {
                if !hc_state_may_leave(*k, keep_tiles) {
                    continue;
                }
                if first.is_none_or(|f| hc_state_leaves_first(*k, e.states[f].0)) {
                    first = Some(i);
                }
            }
            let Some(i) = first else { break };
            gone.push(e.states.remove(i).1);
        }
        for s in gone {
            self.release(s);
        }
    }

    /// Entry `id` was left by a save that will not go on (the device no longer holds what it
    /// was copying): it goes when nothing can resume from it.
    pub fn drop_unresumable(&mut self, id: u64) {
        let gone = self
            .entries
            .get(&id)
            .is_some_and(|e| !hc_resumable(e.states.len() as u64));
        if gone {
            self.remove(id);
        }
    }

    /// A copy into entry `id` failed: nothing of it may be read later.
    pub fn fail(&mut self, id: u64) {
        if let Some(e) = self.entries.get_mut(&id) {
            e.life = hc_abort(hc_begin_write(e.life, hc_tiles(e.life)));
        }
        self.remove(id);
    }
}
