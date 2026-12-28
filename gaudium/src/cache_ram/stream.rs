//! Block-at-a-time streaming of [`HostCache`] entries to and from files and save-behind lanes,
//! plus entry inspection helpers.

use crate::engine::qwen3::prefix_cache::{shared_rows, ImageId};
use crate::verified::{
    hc_begin_write, hc_end_write, hc_may_read, hc_readable, hc_room, hc_take_now, hc_tiles,
    pc_boundary, HcEntry, HcRoom,
};

use super::entry::{Block, Entry, SavedPrompt};
use super::{EngineId, HostCache};

impl HostCache {
    /// Longest complete, single-tile snapshot at or below the requested position.
    /// The engine identity covers non-token inputs such as image digests.
    // TODO(rusty-bends-overhaul): incoming snapshots and mismatched rows cannot be resumed.
    pub(crate) fn snapshot_for(&self, engine: EngineId, prompt: &[i32], limit: usize) -> Option<(u64, usize)> {
        self.entries.iter().filter(|(_, e)| {
            e.engine == engine && !e.incoming && hc_may_read(e.life, 1)
                && e.states.first().is_some_and(|s| s.0 == 1)
                && e.images.is_empty() && e.tile == e.tokens.len() as u64
                && !e.tokens.is_empty() && e.tokens.len() <= limit && prompt.starts_with(&e.tokens)
        }).max_by_key(|(_, e)| (e.tile, e.used)).map(|(&id, e)| (id, e.tokens.len()))
    }

    /// Borrow one whole, immutable snapshot. The store stays borrowed until the
    /// last chunk has been copied, so the mapping cannot leave during a read.
    // TODO(rusty-bends-overhaul): a snapshot borrow is bounded by both its row mapping and the store lock.
    pub(crate) fn snapshot_body(&mut self, id: u64, len: u64) -> Option<&[u8]> {
        let e = self.entries.get_mut(&id)?;
        if e.incoming || e.rows.len() != 1 || !hc_may_read(e.life, 1) {
            return None;
        }
        let bytes = e.rows[0].map.as_slice().get(..usize::try_from(len).ok()?)?;
        self.tick += 1;
        e.used = self.tick;
        Some(bytes)
    }

    /// Check the live cgroup limit again before a read uses temporary buffers.
    pub(crate) fn snapshot_staging(&self, staging: u64) -> Option<crate::hostmem::Admitted> {
        crate::hostmem::Admitted::ask(staging, self.host_now())
    }

    // ---- entries that go to files and come from them, a block at a time ----
    // Another thread copies these while the engine works, and lets go of the store between two
    // blocks: an entry may have been cut, extended or evicted since the last one.

    /// The prompts engine `engine` left here that a file can hold: entry, its tokens, what its rows
    /// hold besides them, and its kept positions, the entry used last first.
    pub fn saved_prompts(&self, engine: EngineId) -> Vec<SavedPrompt> {
        let own = |e: &&Entry| {
            e.engine == engine && hc_readable(e.life) && !e.states.is_empty() && !e.incoming
        };
        let mut out: Vec<(u64, SavedPrompt)> = (self.entries.iter())
            .filter(|(_, e)| own(e))
            .map(|(&entry, e)| {
                let states = e
                    .states
                    .iter()
                    .map(|(k, _)| *k)
                    .filter(|&k| k <= hc_tiles(e.life))
                    .collect();
                (
                    e.used,
                    SavedPrompt {
                        entry,
                        tokens: e.tokens.clone(),
                        images: e.images.clone(),
                        states,
                    },
                )
            })
            .collect();
        out.sort_by(|a, b| b.0.cmp(&a.0));
        out.into_iter().map(|(_, p)| p).collect()
    }

    /// Copies the bytes from `from` on of the rows of tile `block` of entry `id` (`None`: of the
    /// state behind `tiles` whole tiles) to `out`. The checksum the block was saved with. An error
    /// says that the entry no longer holds the first `tiles` tiles of a prompt of the tokens `ids`
    /// whose rows hold `images` besides them.
    // TODO(rusty-bends-overhaul): what is copied belongs to a prompt that starts with `ids` and has the
    // same images in these tiles: the entry is asked every time, under the lock that covers the copy.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_out(
        &self,
        id: u64,
        ids: &[i32],
        images: &[ImageId],
        tiles: u64,
        block: Option<u64>,
        from: usize,
        out: &mut [u8],
    ) -> Result<Option<u64>, &'static str> {
        const GONE: &str = "it left host memory meanwhile";
        let own = |e: &&Entry| {
            let inside = |im: &&ImageId| im.start < pc_boundary(tiles, e.tile);
            hc_may_read(e.life, tiles)
                && e.tokens.starts_with(ids)
                && e.images
                    .iter()
                    .filter(inside)
                    .eq(images.iter().filter(inside))
        };
        let e = self.entries.get(&id).filter(own).ok_or(GONE)?;
        let seg = match block {
            Some(t) if t < tiles => e.rows.get(t as usize),
            Some(_) => None,
            None => e.states.iter().find(|(k, _)| *k == tiles).map(|(_, s)| s),
        };
        let seg = seg
            .filter(|s| from.saturating_add(out.len()) <= s.map.len())
            .ok_or(GONE)?;
        // SAFETY: the range lies inside the mapping (checked above), which nothing changes or unmaps
        // while the store is borrowed.
        unsafe {
            std::ptr::copy_nonoverlapping(seg.map.as_ptr().add(from), out.as_mut_ptr(), out.len())
        };
        Ok(seg.sum)
    }

    /// A prompt from a file starts to come in: an entry of its own, which nothing resumes from before
    /// its state is there. `need`: the bytes of each of its `tiles` tiles, and of its state. An error
    /// says why there is no room for all of it, and nothing was changed.
    // TODO(rusty-bends-overhaul): it is never an entry some lane has a record of: those equal what the
    // lane saved. No lane saves into it before it is whole.
    pub fn open_incoming(
        &mut self,
        engine: EngineId,
        tile: u64,
        tokens: &[i32],
        images: &[ImageId],
        tiles: u64,
        need: [u64; 2],
    ) -> Result<u64, String> {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let bytes = tiles
            .saturating_mul(Self::charge_of(need[0]))
            .saturating_add(Self::charge_of(need[1]));
        let free = hc_take_now(self.ledger.free(), self.host_now(), self.spare_bytes());
        if hc_room(bytes, free, self.evictable(None)) == HcRoom::HcRefuse {
            self.stats.refused += 1;
            return Err(format!(
                "it needs {:.2} GiB of host memory; --cache-ram gives {:.2} and {:.2} can be had now",
                gib(bytes),
                gib(self.ledger.capacity()),
                gib(free.saturating_add(self.evictable(None)))
            ));
        }
        self.tick += 1;
        self.next_id += 1;
        let entry = Entry {
            engine,
            life: HcEntry::HcVacant,
            tile,
            tokens: tokens.to_vec(),
            images: images.to_vec(),
            rows: Vec::new(),
            states: Vec::new(),
            turn: 0,
            ring: None,
            pending: None,
            used: self.tick,
            incoming: true,
        };
        self.entries.insert(self.next_id, entry);
        Ok(self.next_id)
    }

    /// The file of entry `id` ended early: the entry goes, unless all of it is there.
    // TODO(rusty-bends-overhaul): no entry that a lane saved into is dropped here.
    pub fn drop_incoming(&mut self, id: u64) {
        if self.entries.get(&id).is_some_and(|e| e.incoming) {
            self.remove(id);
        }
    }

    /// The save that opened entry `id` ([`Self::open_save`]) goes on a block at a time, between other
    /// work of the card: until [`Self::filled`] no other save goes on with this entry, and no file is
    /// written from it. What it holds whole can be resumed from.
    pub fn fill(&mut self, id: u64) {
        if let Some(e) = self.entries.get_mut(&id) {
            e.incoming = true;
        }
    }

    /// The whole tiles entry `id` holds of a prompt that fills it (`None`: it has gone).
    pub fn filling(&self, id: u64) -> Option<u64> {
        self.entries
            .get(&id)
            .filter(|e| e.incoming)
            .map(|e| hc_tiles(e.life))
    }

    /// How many tokens and images from its start on `prompt` has in common with entry `id`, in rows.
    pub fn shares(&self, id: u64, prompt: &[i32], images: &[ImageId]) -> u64 {
        self.entries
            .get(&id)
            .map_or(0, |e| shared_rows(prompt, images, &e.tokens, &e.images).1)
    }

    /// The next tile of entry `id`, which fills, or with `state` the state behind `at` whole tiles of its
    /// prompt, is whole in `block`. A state may come before its rows: nothing resumes from it until they
    /// are there. `false`: the entry is not where it was, and the block is given back.
    // TODO(rusty-bends-overhaul): tiles are added in order, each once, and a position is one to resume
    // from only behind all of its tiles and its state.
    pub fn put_filled(
        &mut self,
        id: u64,
        at: u64,
        state: bool,
        mut block: Block,
        sum: Option<u64>,
    ) -> bool {
        block.seg.sum = sum;
        self.tick += 1;
        let tick = self.tick;
        let own = |e: &&mut Entry| {
            let place = if state {
                at > 0 && at * e.tile <= e.tokens.len() as u64 && e.states.iter().all(|s| s.0 != at)
            } else {
                hc_tiles(e.life) == at
            };
            e.incoming && e.pending.is_none() && e.rows.len() as u64 == hc_tiles(e.life) && place
        };
        let Some(e) = self.entries.get_mut(&id).filter(own) else {
            self.give_back(block);
            return false;
        };
        e.used = tick;
        if state {
            let i = e.states.partition_point(|s| s.0 < at);
            e.states.insert(i, (at, block.seg));
        } else {
            e.life = hc_end_write(hc_begin_write(e.life, at + 1), at + 1);
            e.rows.push(block.seg);
        }
        true
    }

    /// Nothing more comes into entry `id`, which filled: it is an entry like any other, with at most
    /// `cap` positions, or goes when nothing can resume from it.
    // TODO(rusty-bends-overhaul): afterwards no entry has a position past its rows.
    pub fn filled(&mut self, id: u64, cap: u64, upto: u64) {
        let Some(e) = self.entries.get_mut(&id).filter(|e| e.incoming) else {
            return;
        };
        e.incoming = false;
        let tiles = hc_tiles(e.life);
        let (stay, gone): (Vec<_>, Vec<_>) = e.states.drain(..).partition(|s| s.0 <= tiles);
        e.states = stay;
        gone.into_iter().for_each(|s| self.release(s.1));
        self.drop_unresumable(id);
        self.trim_states(id, cap, upto);
    }

    /// Memory for the next block of entry `id`, charged to the budget. The caller fills it without the
    /// store and gives it to [`Self::put_block`] or [`Self::give_back`].
    pub fn take_block(&mut self, id: u64, bytes: u64) -> Option<Block> {
        self.take_for(id, bytes, false)
    }

    /// The same; `extra`: for the state of a position the conversation can do without
    /// ([`Self::begin_extra`]).
    pub fn take_for(&mut self, id: u64, bytes: u64, extra: bool) -> Option<Block> {
        if !self.entries.contains_key(&id) {
            return None;
        }
        let mut leave = self.make_room(Some(id), Self::charge_of(bytes), 1, extra)?;
        self.alloc(bytes, &mut leave).map(|seg| Block {
            seg,
            bytes: bytes as usize,
        })
    }

    /// The rows of tile `at` of entry `id`, or with `state` the state behind its first `at` tiles,
    /// are whole in `block` and have this checksum. `false`: the entry is not where it was, and the
    /// block is given back.
    // TODO(rusty-bends-overhaul): tiles are added in order, each once, and a state only behind all of
    // the tiles it needs. The entry holds the file's prompt: with its state it stops being incoming,
    // and takes no more blocks.
    pub fn put_block(&mut self, id: u64, at: u64, state: bool, mut block: Block, sum: u64) -> bool {
        block.seg.sum = Some(sum);
        self.tick += 1;
        let tick = self.tick;
        let own = |e: &&mut Entry| {
            e.incoming
                && hc_tiles(e.life) == at
                && e.rows.len() as u64 == at
                && e.pending.is_none()
                && !(state && (at == 0 || !e.states.is_empty()))
        };
        let Some(e) = self.entries.get_mut(&id).filter(own) else {
            self.give_back(block);
            return false;
        };
        e.used = tick;
        if state {
            e.states.push((at, block.seg));
            e.incoming = false;
        } else {
            e.life = hc_end_write(hc_begin_write(e.life, at + 1), at + 1);
            e.rows.push(block.seg);
        }
        true
    }

    /// A block that will not be used.
    pub fn give_back(&mut self, block: Block) {
        self.discard(block.seg);
    }

    /// Whether entry `id` can do without a position after `tiles` whole tiles of its prompt, whose last
    /// one is after `upto`.
    pub fn is_extra(&self, id: u64, tiles: u64, upto: u64) -> bool {
        tiles != upto && self.entries.get(&id).is_none_or(|e| e.turn != tiles)
    }

    /// Kept positions (whole tiles) of entry `id`.
    pub fn states_of(&self, id: u64) -> Vec<u64> {
        self.entries
            .get(&id)
            .map(|e| e.states.iter().map(|(k, _)| *k).collect())
            .unwrap_or_default()
    }

    /// Bytes entry `id` is charged.
    pub fn bytes_of(&self, id: u64) -> u64 {
        self.entries.get(&id).map_or(0, Entry::bytes)
    }
}
