//! Prefix parking, engine side (`--prefix-park-gb`, off by default): a few prompts' prefill rows
//! kept in device memory beside the one served lane.
//!
//! This is a child module of `engine::qwen3` (declared there with `#[path]`).
//!
//! The device tier (`prefix_cache.rs`) resumes a prefill from state the card still holds, and
//! the host tier (`host_tier.rs`) puts that state back from host memory when the card has lost
//! it. On an engine with one lane a second conversation is all it takes to lose it, and a
//! restore from host memory moves a few hundred megabytes through the host link inside the
//! request's time to first token. Parking keeps the displaced prompt on the card: a request
//! that is about to drop a kept position of the held prompt first copies that prompt's rows,
//! the state at the position and the drafter's rings into a parking slot, device to device; a
//! later request whose prompt starts like a parked one gets them copied back and then runs as
//! a device hit: the same tiles, on the same rows, from the same state. Nothing here computes a
//! row, so the tokens of a request are the ones a cold prefill gives.
//!
//! Bytes that need not move do not: a save into the slot of the same conversation copies only
//! the tiles that slot lacks, and a restore copies only the tiles past the rows the device's
//! held prompt shares with the parked one.
//!
//! The parking arena is part of the load's device plan, planned last: it takes what the context
//! and everything else leave, up to the size asked for, and nothing when nothing is left.
//!
//! Every decision is the verified core's (`verified/prefix_park.bend`): where a piece lies in a
//! slot and a slot in the arena, which position is parked and when, which slot is taken, which
//! tiles a copy may skip, which entry a request is restored from, and the life of an entry.
//!
//! The tier is written once for every engine: an engine gives it a [`ParkSite`], its table and
//! the copies between its device state and a slot, and the tier decides everything else. The
//! graph-path engine's copies go through [`HpuDevice::hbm_copy`]: ordinary device-to-device
//! copies, or the idle network DMA engines when `--prefix-park-copy edma` is given and they may
//! be used. The Direct engines copy with eDMA programs prepared at load
//! (`engine/direct_prefix.rs`).

use super::prefix_cache::{shared_rows, ImageId, PrefixCache};
use super::*;
use crate::prefix_park::Config;
pub use crate::synapse::device::HbmCopyStats;
use crate::verified::{
    hc_piece_len, hc_ring_floor, hc_save_ok, pc_boundary, pc_grant_checked, pc_request_may_reuse,
    pk_is_free, pk_may_plan_layout, pk_may_read, pk_must_park,
    pk_park_pick, pk_piece_off, pk_piece_ok,
    pk_restore_from,
    pk_restore_pick, pk_ring_off, pk_ring_use, pk_save_first, pk_slot_better, pk_slot_bytes,
    pk_slot_may_take,
    pk_slot_count, pk_slot_off, pk_state_off, pk_step, PkEv, PkLife,
};

pub use crate::engine::shared::park::{ParkPlan, ParkReport};

/// The geometry of an engine's K/V rows, state and rings, as a load knows it before it
/// allocates.
#[derive(Debug, Clone, Copy)]
pub struct ParkGeometry {
    pub caches: u64,
    pub heads: u64,
    pub row_bytes: u64,
    pub uniform_rows: bool,
    pub tile: u64,
    pub state_bytes: u64,
    pub ring_bytes: u64,
}

/// The parking plan of a load: as many slots of `cfg.rows` rows as `cfg.bytes` holds and as fit
/// beside `base_planned` bytes in `usable` (`None`: the card is not opened, plan what is asked
/// for). `Err`: why this load parks nothing.
pub fn plan(
    cfg: &Config,
    g: &ParkGeometry,
    lanes: u64,
    kept_positions: u64,
    base_planned: u64,
    usable: Option<u64>,
) -> Result<ParkPlan, String> {
    if !pk_may_plan_layout(lanes, kept_positions, g.uniform_rows) {
        return Err(if !g.uniform_rows {
            "asymmetric K/V caches do not share a single row width".into()
        } else {
            format!(
                "an engine with {lanes} lane(s) that keeps {kept_positions} position(s): parking is for one lane with prefix reuse on"
            )
        });
    }
    if g.tile == 0 || g.caches == 0 || g.heads == 0 || g.row_bytes == 0 {
        return Err("this engine has no K/V rows to park".into());
    }
    let cap_tiles = cfg.rows / g.tile;
    if cap_tiles == 0 {
        return Err(format!(
            "a slot of {} rows holds no whole prefill tile of {} rows",
            cfg.rows, g.tile
        ));
    }
    let runs = g.caches * g.heads;
    let piece = hc_piece_len(g.tile, g.row_bytes);
    // (a slot far past any device's memory is refused before its size is built)
    let kv = runs
        .checked_mul(cap_tiles)
        .and_then(|x| x.checked_mul(piece))
        .and_then(|x| x.checked_add(g.state_bytes))
        .and_then(|x| x.checked_add(g.ring_bytes));
    if kv.is_none() {
        return Err("a slot of that many rows is larger than any device".into());
    }
    let slot_bytes = pk_slot_bytes(runs, cap_tiles, piece, g.state_bytes, g.ring_bytes);
    let wanted = pk_slot_count(cfg.bytes, slot_bytes);
    let slots = match usable {
        // the planner's rule for what is planned after the context: what fits, or nothing
        Some(usable) => pc_grant_checked(
            crate::core::hbm::grant_prefix_slots(wanted, slot_bytes, base_planned, usable),
            slot_bytes,
            base_planned,
            usable,
        ),
        None => wanted,
    };
    if slots == 0 {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        return Err(match usable {
            Some(u) if wanted > 0 => format!(
                "no slot of {:.2} GiB fits beside the rest of the plan ({:.2} of {:.2} GiB usable)",
                gib(slot_bytes),
                gib(base_planned),
                gib(u)
            ),
            _ => format!(
                "{:.2} GiB holds no slot of {:.2} GiB ({} rows)",
                gib(cfg.bytes),
                gib(slot_bytes),
                cfg.rows
            ),
        });
    }
    Ok(ParkPlan {
        slots,
        slot_bytes,
        cap_tiles,
        runs,
        piece,
        state_bytes: g.state_bytes,
        ring_bytes: g.ring_bytes,
        tile: g.tile,
    })
}

/// Counters since the engine was loaded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParkStats {
    pub slots: u64,
    pub slot_rows: u64,
    pub arena_bytes: u64,
    pub entries: u64,
    pub parks: u64,
    pub park_bytes: u64,
    pub restores: u64,
    pub restore_bytes: u64,
    pub evictions: u64,
    pub edma_copies: u64,
    pub d2d_copies: u64,
}

struct Entry {
    life: PkLife,
    /// Whole tiles of rows the slot holds; the slot's state is the state after them.
    tiles: u64,
    /// The prompt the rows belong to, whole (its rows past `tiles` are not in the slot), and
    /// its image runs.
    held: Vec<i32>,
    held_images: Vec<ImageId>,
    /// A table that describes exactly this entry, asked where it would resume a prompt.
    table: PrefixCache,
    /// First position whose drafter row is valid in the slot's ring image (`None`: no image).
    ring_from: Option<u64>,
    /// When the entry was last written or read (a counter).
    used: u64,
}

impl Entry {
    fn free() -> Self {
        Self {
            life: PkLife::PkFree,
            tiles: 0,
            held: Vec::new(),
            held_images: Vec::new(),
            table: PrefixCache::off(),
            ring_from: None,
            used: 0,
        }
    }
}

/// Where a load's parking slots lie, and where each part of a slot is: the verified layout
/// (`pk_slot_off`, `pk_piece_off`, `pk_state_off`, `pk_ring_off`) put at the arena's address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotLayout {
    pub base: u64,
    pub plan: ParkPlan,
}

impl SlotLayout {
    /// Device address of slot `i`. `Err`: not a slot of the arena.
    pub fn slot_addr(&self, i: usize) -> Result<u64, String> {
        if (i as u64) < pk_slot_count(self.plan.bytes(), self.plan.slot_bytes) {
            Ok(self.base + pk_slot_off(i as u64, self.plan.slot_bytes))
        } else {
            Err(format!("prefix park: no slot {i}"))
        }
    }

    /// Address in slot `i` of the rows of tile `t` of run `run`. `Err`: no place in a slot.
    pub fn piece_addr(&self, i: usize, run: u64, t: u64) -> Result<u64, String> {
        let p = &self.plan;
        if !pk_piece_ok(run, t, p.runs, p.cap_tiles) {
            return Err(format!(
                "prefix park: tile {t} of run {run} has no place in a slot of {} runs of {} tiles",
                p.runs, p.cap_tiles
            ));
        }
        Ok(self.slot_addr(i)? + pk_piece_off(run, t, p.cap_tiles, p.piece))
    }

    /// Offset in a slot of the kept state.
    pub fn state_off(&self) -> u64 {
        pk_state_off(self.plan.runs, self.plan.cap_tiles, self.plan.piece)
    }

    /// Offset in a slot of the drafter's rings.
    pub fn ring_off(&self) -> u64 {
        pk_ring_off(self.plan.runs, self.plan.cap_tiles, self.plan.piece, self.plan.state_bytes)
    }
}

/// What parking asks of an engine: its table of kept positions, and the copies between its
/// device state and a parking slot. Every decision is the tier's ([`ParkTier`]); a site only
/// moves the bytes it is told to, and fails when it cannot move all of them.
pub trait ParkSite {
    fn table(&self) -> &PrefixCache;
    fn table_mut(&mut self) -> &mut PrefixCache;
    /// Whole tiles of rows the engine's K/V caches hold.
    fn row_tiles(&self) -> u64;
    /// Copies into parking slot `slot` the rows of tiles `from .. to`, the state the engine
    /// keeps in its slot `kept`, and the drafter's rings when the plan has them.
    fn park(&mut self, slot: usize, from: u64, to: u64, kept: usize) -> Result<HbmCopyStats, String>;
    /// Copies back from parking slot `slot` the rows of tiles `from .. to`, its state into the
    /// engine's slot `kept` (`None`: a slot holds it already), and its rings when `ring`.
    fn unpark(
        &mut self,
        slot: usize,
        from: u64,
        to: u64,
        kept: Option<usize>,
        ring: bool,
    ) -> Result<HbmCopyStats, String>;
    /// The device rows of the first `tiles` tiles were just replaced by a copy.
    fn rows_replaced(&mut self, _tiles: u64) {}
}

/// The parking tier of a loaded engine.
pub struct ParkTier {
    layout: SlotLayout,
    entries: Vec<Entry>,
    ctx_rows: u64,
    tick: u64,
    stats: ParkStats,
    last: ParkReport,
    verbose: bool,
}

/// Ranges that follow each other in both places go as one copy.
#[cfg(test)]
fn merge(mut pieces: Vec<(u64, u64, u64)>) -> Vec<(u64, u64, u64)> {
    pieces.sort_unstable();
    let mut merged: Vec<(u64, u64, u64)> = Vec::with_capacity(pieces.len());
    for p in pieces {
        match merged.last_mut() {
            Some(l) if l.0 + l.2 == p.0 && l.1 + l.2 == p.1 => l.2 += p.2,
            _ => merged.push(p),
        }
    }
    merged
}

pub(crate) fn images_upto(images: &[ImageId], rows: u64) -> Vec<ImageId> {
    images.iter().copied().filter(|im| im.start < rows).collect()
}

impl ParkTier {
    pub fn new(base: u64, plan: ParkPlan, _edma: bool, ctx_rows: u64, verbose: bool) -> Self {
        Self {
            layout: SlotLayout { base, plan },
            entries: (0..plan.slots).map(|_| Entry::free()).collect(),
            ctx_rows,
            tick: 0,
            stats: ParkStats {
                slots: plan.slots,
                slot_rows: plan.slot_rows(),
                arena_bytes: plan.bytes(),
                ..ParkStats::default()
            },
            last: ParkReport::default(),
            verbose,
        }
    }

    pub fn last(&self) -> ParkReport {
        self.last
    }

    pub fn layout(&self) -> SlotLayout {
        self.layout
    }

    pub fn stats(&self) -> ParkStats {
        let mut s = self.stats;
        s.entries = self.entries.iter().filter(|e| pk_may_read(e.life)).count() as u64;
        s
    }

    /// The entry's life changes only here, through the verified step. What a slot that is no
    /// longer readable after a failed copy or a drop described is forgotten (its life is the
    /// step's).
    fn step(&mut self, i: usize, ev: PkEv) {
        let life = pk_step(self.entries[i].life, ev);
        if !pk_may_read(life) && matches!(ev, PkEv::PkWriteFail | PkEv::PkReadFail | PkEv::PkDrop) {
            self.entries[i] = Entry::free();
        }
        self.entries[i].life = life;
    }

    fn note_copy(&mut self, st: &HbmCopyStats) {
        self.last.edma |= st.edma;
        self.last.submit_ms += st.submit_s * 1e3;
        self.last.wait_ms += st.wait_s * 1e3;
        if st.edma {
            self.stats.edma_copies += 1;
        } else {
            self.stats.d2d_copies += 1;
        }
    }

    /// Start of a request, before a host tier. Parks the held prompt when the request is about
    /// to drop a kept position of it that no slot holds, and returns the position a parked
    /// prompt would resume the request from on the card (0: none would). Nothing is copied back
    /// yet: a host tier runs first (it may still save what the lane holds, and restores only
    /// what lies past that position), then [`Self::restore_request`].
    /// A request whose held prompt is not to be parked: what parking did is reported afresh.
    pub fn skip_park(&mut self) {
        self.last = ParkReport::default();
    }

    pub fn begin_request(
        &mut self,
        site: &mut dyn ParkSite,
        prompt: &[i32],
        images: &[ImageId],
        wanted: bool,
        rows_zeroed: bool,
    ) -> Result<u64, String> {
        self.last = ParkReport::default();
        let table = site.table();
        let tile = table.tile();

        // the held prompt is parked when the request drops a kept position of it no slot holds
        let peek = table.peek(prompt, images, wanted, rows_zeroed);
        let mut park_tiles = 0u64;
        let mut park_slot = None;
        // (rows that were only read ahead are not worth a slot)
        let (asked, asked_images, asked_slots) = table.asked();
        for &(t, s) in &asked_slots {
            if pk_park_pick(t, self.layout.plan.cap_tiles, park_tiles) {
                park_tiles = t;
                park_slot = Some(s);
            }
        }
        let park_rows = pc_boundary(park_tiles, tile);
        let (held, held_images) = (asked.to_vec(), asked_images.to_vec());
        let parked = self.entries.iter().any(|e| {
            pk_may_read(e.life)
                && e.tiles == park_tiles
                && e.held.len() as u64 >= park_rows
                && held.len() as u64 >= park_rows
                && e.held[..park_rows as usize] == held[..park_rows as usize]
                && images_upto(&e.held_images, park_rows) == images_upto(&held_images, park_rows)
        });
        // the entry the request would be restored from is not the slot the held prompt is
        // parked into (asked first, so that a full arena does not evict the very prompt that is
        // asked for)
        let keep = self.pick(table, prompt, images, wanted, rows_zeroed).map(|(i, _)| i);
        if let Some(src_slot) = park_slot {
            if pk_must_park(rows_zeroed, peek.cap, park_rows, parked) {
                // only rows a prefill wrote, in tiles the caches hold (the host tier's own rule)
                if hc_save_ok(park_tiles, tile, held.len() as u64, site.row_tiles()) {
                    self.save(site, park_tiles, src_slot, &held, &held_images, keep)?;
                }
            }
        }
        // (asked again: the save may have changed an entry)
        Ok(self
            .pick(site.table(), prompt, images, wanted, rows_zeroed)
            .map_or(0, |(i, _)| pc_boundary(self.entries[i].tiles, tile)))
    }

    /// After a host tier, when it restored nothing: copies back the start of the request's
    /// prompt from the slot that resumes it furthest, when that is further than the device
    /// does. Returns what [`PrefixCache::plan_from`] takes after a restore: `(common token
    /// prefix, shared rows)` of the prompt and the parked prompt, or `None` when nothing was
    /// restored.
    pub fn restore_request(
        &mut self,
        site: &mut dyn ParkSite,
        prompt: &[i32],
        images: &[ImageId],
        wanted: bool,
        rows_zeroed: bool,
    ) -> Result<Option<(u64, u64)>, String> {
        let Some((i, own)) = self.pick(site.table(), prompt, images, wanted, rows_zeroed) else {
            return Ok(None);
        };
        self.restore(site, i, prompt, images, own).map(Some)
    }

    /// The entry a request is restored from and the position the device alone resumes it from:
    /// the readable entry whose table resumes the prompt furthest, when that is further than
    /// the device does (`pk_restore_pick`). `None` for a request that may take nothing over,
    /// and after a reset that zeroed the K/V rows (those are left to the host tier and the
    /// prefill: nothing is copied over them here, and no tile of them is taken for a parked
    /// prompt's).
    fn pick(
        &self,
        table: &PrefixCache,
        prompt: &[i32],
        images: &[ImageId],
        wanted: bool,
        rows_zeroed: bool,
    ) -> Option<(usize, u64)> {
        if !pc_request_may_reuse(wanted, rows_zeroed, table.enabled()) {
            return None;
        }
        let tile = table.tile();
        let own = table.peek(prompt, images, wanted, rows_zeroed).resume;
        let mut best = own;
        let mut found = None;
        for (i, e) in self.entries.iter().enumerate() {
            let offer = e.table.peek(prompt, images, wanted, false).resume;
            if pk_restore_pick(pk_may_read(e.life), best, offer, pc_boundary(e.tiles, tile)) {
                best = offer;
                found = Some(i);
            }
        }
        found.map(|i| (i, own))
    }

    /// Copies the held prompt's first `tiles` tiles, the state kept after them (the engine's
    /// slot `src_slot`) and the drafter's rings into a parking slot.
    fn save(
        &mut self,
        site: &mut dyn ParkSite,
        tiles: u64,
        src_slot: usize,
        held: &[i32],
        held_images: &[ImageId],
        keep: Option<usize>,
    ) -> Result<(), String> {
        let tile = site.table().tile();
        let t0 = Instant::now();
        // the slot: the one whose entry the prompt continues from furthest, else a free one,
        // else the one used longest ago
        let mut best: Option<(usize, u64, bool, u64)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if !pk_slot_may_take(keep == Some(i)) {
                continue;
            }
            let free = pk_is_free(e.life);
            let (_, shared) = shared_rows(held, held_images, &e.held, &e.held_images);
            let first = pk_save_first(pk_may_read(e.life), shared, e.tiles, tile, tiles);
            let better = match best {
                None => true,
                Some((_, bf, bfree, bused)) => pk_slot_better(first, free, e.used, bf, bfree, bused),
            };
            if better {
                best = Some((i, first, free, e.used));
            }
        }
        let Some((i, first, free, _)) = best else {
            return Ok(());
        };
        if !free && first == 0 {
            self.stats.evictions += 1;
        }
        self.step(i, PkEv::PkBeginWrite);
        match site.park(i, first, tiles, src_slot) {
            Err(e) => {
                self.step(i, PkEv::PkWriteFail);
                Err(format!("prefix park: copy into slot {i}: {e}"))
            }
            Ok(st) => {
                self.step(i, PkEv::PkWriteOk);
                self.tick += 1;
                let ring_from = (self.layout.plan.ring_bytes > 0).then(|| site.table().ring_from());
                // a table of one position that describes exactly this entry
                let mut table =
                    PrefixCache::new(tile, 1, self.layout.plan.state_bytes, true, self.ctx_rows);
                table.adopt_restored(held, held_images, tiles, ring_from.unwrap_or(pc_boundary(tiles, tile)));
                table.restore_done(tiles);
                let e = &mut self.entries[i];
                e.tiles = tiles;
                e.held = held.to_vec();
                e.held_images = held_images.to_vec();
                e.table = table;
                e.ring_from = ring_from;
                e.used = self.tick;
                self.note_copy(&st);
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                self.last.parked = true;
                self.last.park_bytes = st.bytes;
                self.last.park_ms = ms;
                self.stats.parks += 1;
                self.stats.park_bytes += st.bytes;
                if self.verbose {
                    eprintln!(
                        "[gaudium] prefix park: parked {} rows in slot {i} (tiles {first}..{tiles} copied, {:.1} MiB in {:.2} ms, {} ranges by {}: submit {:.3} ms, wait {:.3} ms)",
                        pc_boundary(tiles, tile),
                        st.bytes as f64 / (1u64 << 20) as f64,
                        ms,
                        st.ranges,
                        if st.edma { "edma" } else { "d2d" },
                        st.submit_s * 1e3,
                        st.wait_s * 1e3,
                    );
                }
                Ok(())
            }
        }
    }

    /// Copies the rows, the state and the rings of slot `i` back to the device, and makes the
    /// engine's table describe them.
    fn restore(
        &mut self,
        site: &mut dyn ParkSite,
        i: usize,
        prompt: &[i32],
        images: &[ImageId],
        own: u64,
    ) -> Result<(u64, u64), String> {
        let tile = site.table().tile();
        let t0 = Instant::now();
        let (tiles, e_held, e_images, image_from) = {
            let e = &self.entries[i];
            (e.tiles, e.held.clone(), e.held_images.clone(), e.ring_from)
        };
        let pos = pc_boundary(tiles, tile);
        let tokens = e_held
            .get(..pos as usize)
            .map(<[i32]>::to_vec)
            .ok_or_else(|| format!("prefix park: slot {i} holds {} of {pos} rows' tokens", e_held.len()))?;
        let tok_images = images_upto(&e_images, pos);
        // what the prompt shares with the parked prompt, whole, as `plan_from` takes it after a
        // restore (its resume rule needs the shared rows to reach past the resume position)
        let shared = shared_rows(prompt, images, &e_held, &e_images);
        // tiles the device still holds of the same rows: the whole tiles inside what its held
        // prompt shares with the parked one
        let (_, dev_shared) = {
            let (h, im) = site.table().held();
            shared_rows(&e_held, &e_images, h, im)
        };
        let from = pk_restore_from(dev_shared, tile, tiles);
        let use_ring = pk_ring_use(image_from.is_some(), image_from.unwrap_or(0), pos);
        let ring_from = hc_ring_floor(self.layout.plan.ring_bytes, use_ring, image_from.unwrap_or(0), pos);

        // the table describes the restored rows from here on; the state's slot is in the middle
        // of a write until the copy has ended
        let dst_slot = site.table_mut().adopt_restored(&tokens, &tok_images, tiles, ring_from);
        self.step(i, PkEv::PkBeginRead);
        match site.unpark(i, from, tiles, dst_slot, use_ring) {
            Err(e) => {
                // nothing of a copy that failed may be read later, by the table or by a host tier
                self.step(i, PkEv::PkReadFail);
                let table = site.table_mut();
                table.restore_done(0);
                table.clear();
                site.rows_replaced(tiles);
                Err(format!("prefix park: copy from slot {i}: {e}"))
            }
            Ok(st) => {
                self.step(i, PkEv::PkReadOk);
                site.table_mut().restore_done(tiles);
                site.rows_replaced(tiles);
                self.tick += 1;
                self.entries[i].used = self.tick;
                self.note_copy(&st);
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                self.last.restored = true;
                self.last.restore_bytes = st.bytes;
                self.last.restore_ms = ms;
                self.last.restore_rows = pos.saturating_sub(own);
                self.last.restore_skipped_tiles = from;
                self.stats.restores += 1;
                self.stats.restore_bytes += st.bytes;
                if self.verbose {
                    eprintln!(
                        "[gaudium] prefix park: restored {pos} rows from slot {i} (tiles {from}..{tiles} copied, {:.1} MiB in {:.2} ms, {} ranges by {}: submit {:.3} ms, wait {:.3} ms; the device alone offered row {own})",
                        st.bytes as f64 / (1u64 << 20) as f64,
                        ms,
                        st.ranges,
                        if st.edma { "edma" } else { "d2d" },
                        st.submit_s * 1e3,
                        st.wait_s * 1e3,
                    );
                }
                Ok(shared)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_park::CopyPath;
    use crate::verified::pk_may_plan;

    fn geometry() -> ParkGeometry {
        // 32 caches of 4 heads, 512-byte rows, tiles of 512 rows, as the served model's trunk
        ParkGeometry {
            caches: 32,
            heads: 4,
            row_bytes: 512,
            uniform_rows: true,
            tile: 512,
            state_bytes: 156_893_184,
            ring_bytes: 183_500_800,
        }
    }

    fn cfg(gb: f64, rows: u64) -> Config {
        Config {
            bytes: (gb * (1u64 << 30) as f64) as u64,
            rows,
            copy: CopyPath::D2d,
        }
    }

    #[test]
    fn the_plan_takes_what_is_left_and_never_more_than_asked() {
        let g = geometry();
        let gib = 1u64 << 30;
        let p = plan(&cfg(2.5, 4096), &g, 1, 8, 0, None).unwrap();
        assert_eq!(p.cap_tiles, 8);
        assert_eq!(p.slot_rows(), 4096);
        assert_eq!(p.slot_bytes, 4096 * 512 * 128 + g.state_bytes + g.ring_bytes);
        assert_eq!(p.slots, (2.5 * gib as f64) as u64 / p.slot_bytes);
        assert!(p.bytes() <= (2.5 * gib as f64) as u64);
        // beside a plan that leaves room for one slot only
        let base = 90 * gib;
        let usable = base + p.slot_bytes + 1;
        let q = plan(&cfg(2.5, 4096), &g, 1, 8, base, Some(usable)).unwrap();
        assert_eq!(q.slots, 1);
        // beside a plan that leaves no room: nothing, with the numbers
        let e = plan(&cfg(2.5, 4096), &g, 1, 8, base, Some(base + p.slot_bytes - 1)).unwrap_err();
        assert!(e.contains("fits beside"), "{e}");
        // a plan already over the card
        assert!(plan(&cfg(2.5, 4096), &g, 1, 8, base, Some(base - 1)).is_err());
        // several lanes, no kept position, or non-uniform K/V row layout: nothing is planned
        assert!(plan(&cfg(2.5, 4096), &g, 2, 8, 0, None).is_err());
        assert!(plan(&cfg(2.5, 4096), &g, 1, 0, 0, None).is_err());
        assert!(plan(&cfg(2.5, 4096), &ParkGeometry { uniform_rows: false, ..g }, 1, 8, 0, None).is_err());
        // a size that holds no slot, and a slot of less than a tile
        assert!(plan(&cfg(0.1, 4096), &g, 1, 8, 0, None).is_err());
        assert!(plan(&cfg(2.5, 256), &g, 1, 8, 0, None).is_err());
    }

    #[test]
    fn slots_and_their_parts_lie_inside_the_arena_and_apart() {
        let g = geometry();
        let p = plan(&cfg(4.0, 2048), &g, 1, 8, 0, None).unwrap();
        let tier = ParkTier::new(0x1000_0000_0000, p, false, 0, false).layout();
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for i in 0..p.slots as usize {
            let a = tier.slot_addr(i).unwrap();
            assert!(a + p.slot_bytes <= tier.base + p.bytes());
            for run in 0..p.runs {
                for t in 0..p.cap_tiles {
                    assert!(pk_piece_ok(run, t, p.runs, p.cap_tiles));
                    spans.push((a + pk_piece_off(run, t, p.cap_tiles, p.piece), p.piece));
                }
            }
            assert!(pk_piece_off(p.runs - 1, p.cap_tiles - 1, p.cap_tiles, p.piece) + p.piece <= tier.state_off());
            spans.push((a + tier.state_off(), p.state_bytes));
            spans.push((a + tier.ring_off(), p.ring_bytes));
            assert_eq!(tier.ring_off() + p.ring_bytes, p.slot_bytes);
        }
        assert!(tier.slot_addr(p.slots as usize).is_err());
        spans.sort_unstable();
        for w in spans.windows(2) {
            assert!(w[0].0 + w[0].1 <= w[1].0, "two parts of the arena overlap");
        }
        // a tile or a run past the slot has no place
        assert!(!pk_piece_ok(p.runs, 0, p.runs, p.cap_tiles));
        assert!(!pk_piece_ok(0, p.cap_tiles, p.runs, p.cap_tiles));
    }

    #[test]
    fn tiles_of_one_run_go_as_one_copy() {
        let g = geometry();
        let p = plan(&cfg(4.0, 2048), &g, 1, 8, 0, None).unwrap();
        // device rows of one head in one chunk follow each other; so do the slot's
        let dev0 = 0x2000_0000u64;
        let pieces: Vec<(u64, u64, u64)> = (0..p.cap_tiles)
            .map(|t| (dev0 + t * p.piece, 0x9000_0000 + pk_piece_off(3, t, p.cap_tiles, p.piece), p.piece))
            .collect();
        let m = merge(pieces);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].2, p.cap_tiles * p.piece);
    }

    #[test]
    fn the_rules_decide_what_is_parked_and_restored() {
        // today's choice: the furthest kept position a slot of 8 tiles holds
        let mut best = 0;
        for t in [2u64, 5, 8, 11, 3] {
            if pk_park_pick(t, 8, best) {
                best = t;
            }
        }
        assert_eq!(best, 8);
        // parked only when the request drops the position, the rows are not zeroed and no slot
        // holds it
        assert!(pk_must_park(false, 1000, 4096, false));
        assert!(!pk_must_park(false, 4096, 4096, false));
        assert!(!pk_must_park(true, 1000, 4096, false));
        assert!(!pk_must_park(false, 1000, 4096, true));
        // today's choice of slot: the one the prompt continues, then a free one, then the one
        // used longest ago
        assert!(pk_slot_better(3, false, 9, 0, true, 0));
        assert!(!pk_slot_better(0, true, 0, 3, false, 9));
        assert!(pk_slot_better(0, true, 5, 0, false, 1));
        assert!(pk_slot_better(0, false, 1, 0, false, 5));
        assert!(!pk_slot_better(0, false, 5, 0, false, 1));
        // today's savings: a whole shared entry is not copied again, on a save or a restore
        assert_eq!(pk_save_first(true, 4 * 512, 4, 512, 6), 4);
        assert_eq!(pk_restore_from(4 * 512 + 100, 512, 4), 4);
        // a ring image is put back only when it has a valid row before the resume point
        assert!(pk_ring_use(true, 100, 512));
        assert!(!pk_ring_use(true, 512, 512));
        assert!(!pk_ring_use(false, 0, 512));
        // parking is planned for one lane that keeps a position and uses uniform K/V row widths
        assert!(pk_may_plan(1, 8));
        assert!(!pk_may_plan(2, 8));
        assert!(!pk_may_plan(1, 0));
        assert!(pk_may_plan_layout(1, 8, true));
        assert!(!pk_may_plan_layout(1, 8, false));
        assert!(!pk_may_plan_layout(2, 8, true));
        // a save into the same conversation's slot copies only the new tiles
        assert_eq!(pk_save_first(true, 3 * 512 + 40, 3, 512, 5), 3);
        assert_eq!(pk_save_first(true, 3 * 512 + 40, 3, 512, 2), 0);
        assert_eq!(pk_save_first(true, 3 * 512 - 1, 3, 512, 5), 0);
        assert_eq!(pk_save_first(false, 3 * 512 + 40, 3, 512, 5), 0);
        // a restore copies only the tiles past what the device shares with the entry
        assert_eq!(pk_restore_from(1100, 512, 6), 2);
        assert_eq!(pk_restore_from(0, 512, 6), 0);
        assert_eq!(pk_restore_from(9000, 512, 6), 6);
        // restored only from a readable entry, at its position, when that is further
        assert!(pk_restore_pick(true, 512, 2048, 2048));
        assert!(!pk_restore_pick(false, 512, 2048, 2048));
        assert!(!pk_restore_pick(true, 2048, 2048, 2048));
        assert!(!pk_restore_pick(true, 512, 1024, 2048));
        // a failed copy frees the slot; only a whole copy can be read
        let w = pk_step(PkLife::PkFree, PkEv::PkBeginWrite);
        assert!(!pk_may_read(w));
        assert!(pk_may_read(pk_step(w, PkEv::PkWriteOk)));
        assert!(!pk_may_read(pk_step(w, PkEv::PkWriteFail)));
        let r = pk_step(pk_step(w, PkEv::PkWriteOk), PkEv::PkBeginRead);
        assert!(!pk_may_read(pk_step(r, PkEv::PkReadFail)));
        assert!(pk_may_read(pk_step(r, PkEv::PkReadOk)));
    }
}
