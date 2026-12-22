//! Prompt reuse of the Direct engines: device copies of the state later rows overwrite (attention
//! rings, recurrent state), the shared table of which prompt position each copy belongs to
//! ([`PrefixCache`]), and prefix parking ([`ParkTier`]), which keeps whole prompts another
//! conversation pushed off the card.
//!
//! An engine describes its prompt state once, in the kinds prompt reuse knows:
//! - **append-only rows** (full-attention K/V, [`Rows`]): they stay where the prefill wrote them.
//!   A kept position is never behind the held prompt's end, and generation writes past that end,
//!   so a slot needs no copy of them; a parked prompt copies them out and back by whole chunks;
//! - **rings and running state** (sliding-window and drafter caches, recurrent state: the `live`
//!   spans): later rows overwrite them, so a slot holds one copy of all of them, written behind a
//!   drained prompt tile and read before the first tile of a request that starts like the held
//!   prompt.
//!
//! What to keep, where to resume, which parked prompt to evict and when to copy one back are the
//! shared planner's and the parking tier's decisions, the same as on the graph path; this file
//! only prepares the copies (at load: nothing is prepared or allocated per request) and runs them.
use super::qwen3::park_tier::{self, HbmCopyStats, ParkPlan, ParkReport, ParkSite, ParkTier, SlotLayout};
use super::qwen3::prefix_cache::{ImageId, Plan, PrefixCache, PrefixStats};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagSession, PreparedDag},
    tpc::Element,
};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// Asked before every use of the card.
type Guard<'a> = &'a dyn Fn() -> std::result::Result<(), String>;

/// Most positions an engine keeps.
pub(crate) const MAX_SLOTS: u64 = 16;

struct Slot {
    save: PreparedDag,
    restore: PreparedDag,
}

pub(super) struct Snapshots {
    table: PrefixCache,
    slots: Vec<Slot>,
    park: Option<Parking>,
}

/// Rows an engine only ever appends (full-attention K/V). Each cache is `chunks` chunks of one
/// size, and chunk `c` of every cache holds the rows `c * chunk_rows .. (c + 1) * chunk_rows`,
/// in whatever order inside it: a copy of whole chunks moves whole rows.
#[derive(Debug, Clone)]
pub(super) struct Rows {
    pub caches: Vec<Span>,
    pub chunks: u64,
    pub chunk_rows: u64,
}

impl Rows {
    /// Bytes of one chunk of one cache, and of one row of it.
    // TODO(rusty-bends-overhaul): every cache is `chunks` cache-line aligned chunks of one size
    // that holds a whole number of bytes per row, and no two caches overlap.
    pub(super) fn chunk_bytes(&self) -> Result<(u64, u64)> {
        let first = self.caches.first().ok_or("no K/V rows")?;
        let bytes = first.bytes().checked_div(self.chunks).unwrap_or(0);
        let ok = |c: &Span| {
            c.bytes() == first.bytes()
                && c.address().is_multiple_of(CACHE_LINE)
                && self.chunks.checked_mul(bytes) == Some(c.bytes())
        };
        if bytes == 0
            || self.chunk_rows == 0
            || !bytes.is_multiple_of(CACHE_LINE)
            || !bytes.is_multiple_of(self.chunk_rows)
            || !self.caches.iter().all(ok)
            || self.caches.iter().enumerate().any(|(i, a)| self.caches[..i].iter().any(|b| a.overlaps(*b)))
        {
            return Err("K/V caches are not whole chunks of one size".into());
        }
        Ok((bytes, bytes / self.chunk_rows))
    }

    /// The parking geometry of these rows and of `state_bytes` of live state, prefilled in tiles
    /// of `tile` rows: every cache is one run of `row_bytes` rows.
    pub(super) fn geometry(&self, tile: u64, state_bytes: u64) -> Result<park_tier::ParkGeometry> {
        let (_, row_bytes) = self.chunk_bytes()?;
        if tile == 0 || !self.chunk_rows.is_multiple_of(tile) {
            return Err(format!("a K/V chunk of {} rows is no whole number of {tile}-row tiles", self.chunk_rows).into());
        }
        Ok(park_tier::ParkGeometry {
            caches: self.caches.len() as u64,
            heads: 1,
            row_bytes,
            uniform_rows: true,
            tile,
            state_bytes,
            ring_bytes: 0,
        })
    }
}

/// The parking plan of a Direct load (`--prefix-park-gb`): slots of whole chunks, at least the
/// rows asked for and at most the context's, with `kept` positions kept on the card, beside
/// `base_planned` bytes of the rest of the plan in `usable` (`None`: what is asked).
pub(super) fn park_plan(
    cfg: &crate::prefix_park::Config,
    rows: &Rows,
    tile: u64,
    state_bytes: u64,
    kept: u64,
    base_planned: u64,
    usable: Option<u64>,
) -> Result<ParkPlan> {
    let g = rows.geometry(tile, state_bytes)?;
    let whole = cfg
        .rows
        .div_ceil(rows.chunk_rows)
        .min(rows.chunks)
        .checked_mul(rows.chunk_rows)
        .ok_or("park rows overflow")?;
    let asked = *cfg;
    let cfg = crate::prefix_park::Config { rows: whole, ..asked };
    park_tier::plan(&cfg, &g, 1, kept, base_planned, usable).map_err(|e| {
        format!(
            "{} {:.2} with {} {} ({whole} rows in whole chunks of {}): {e}",
            crate::prefix_park::FLAG_GB,
            asked.bytes as f64 / (1u64 << 30) as f64,
            crate::prefix_park::FLAG_ROWS,
            asked.rows,
            rows.chunk_rows,
        )
        .into()
    })
}

/// Parking on a Direct engine: the tier, and its copies, prepared at load.
struct Parking {
    tier: ParkTier,
    rows: Rows,
    /// Per parking slot: per chunk, the copies of its rows out to the slot and back.
    chunks: Vec<Vec<[Vec<PreparedDag>; 2]>>,
    /// Per parking slot: the copies of the live state out to the slot and back.
    state: Vec<[PreparedDag; 2]>,
    /// Bytes of one chunk of every cache, and of the live state.
    chunk_bytes: u64,
    state_bytes: u64,
}

/// Linear copies in one program at most (the reset copy budget the Direct copies were
/// qualified with), and the largest one.
const COPIES_PER_PROGRAM: usize = 32;
const LARGEST_COPY: u64 = 32 << 20;

/// `[from, to]` of the rows of chunk `c` of every cache in parking slot `slot` of the arena
/// `arena` laid out by `at`, which holds `tiles_per_chunk` tiles of a chunk.
// TODO(rusty-bends-overhaul): a chunk's rows of cache `r` go to the slot's place of run `r`'s
// tiles `c * tiles_per_chunk ..`, which follow one another inside the slot's row area; no two
// places overlap, and none overlaps a cache.
fn chunk_pieces(at: &SlotLayout, arena: Span, rows: &Rows, slot: usize, c: u64) -> Result<Vec<[Span; 2]>> {
    let (bytes, _) = rows.chunk_bytes()?;
    let p = &at.plan;
    let tiles = rows.chunk_rows / p.tile.max(1);
    if c >= rows.chunks || p.runs != rows.caches.len() as u64 || tiles == 0 || tiles.checked_mul(p.piece) != Some(bytes) {
        return Err(format!("chunk {c} has no place in a parking slot").into());
    }
    rows.caches
        .iter()
        .enumerate()
        .map(|(r, &cache)| {
            let first = c * tiles;
            let last = first + tiles - 1;
            let addr = at.piece_addr(slot, r as u64, first)?;
            if at.piece_addr(slot, r as u64, last)? != addr + (tiles - 1) * p.piece {
                return Err("a chunk's tiles do not follow one another in a slot".into());
            }
            let to = arena.subspan(addr.checked_sub(arena.address()).ok_or("slot below the arena")?, bytes)?;
            let from = cache.subspan(c * bytes, bytes)?;
            if to.overlaps(from) {
                return Err("a parking slot overlaps the K/V caches".into());
            }
            Ok([from, to])
        })
        .collect()
}

/// `(from, to)` linear copies of `pieces` (`[device, slot]`) out to the slot (`save`) or back,
/// of at most [`LARGEST_COPY`] bytes each.
// TODO(rusty-bends-overhaul): the copies cover each piece once, in order, and none is longer
// than the qualified copy.
fn split_copies(pieces: &[[Span; 2]], save: bool) -> Result<Vec<(Span, Span)>> {
    let mut copies = Vec::new();
    for &[dev, kept] in pieces {
        let (from, to) = if save { (dev, kept) } else { (kept, dev) };
        if from.bytes() != to.bytes() || from.bytes() == 0 {
            return Err("a Direct parking copy changes size".into());
        }
        let mut off = 0;
        while off < from.bytes() {
            let n = (from.bytes() - off).min(LARGEST_COPY);
            copies.push((from.subspan(off, n)?, to.subspan(off, n)?));
            off += n;
        }
    }
    Ok(copies)
}

/// Programs that run [`split_copies`], [`COPIES_PER_PROGRAM`] to a program.
fn chunk_copies(session: &mut DagSession, pieces: &[[Span; 2]], save: bool) -> Result<Vec<PreparedDag>> {
    split_copies(pieces, save)?
        .chunks(COPIES_PER_PROGRAM)
        .map(|batch| {
            let nodes = batch
                .iter()
                .map(|&(a, b)| {
                    let op = EdmaTransfer::linear(a, b, u32::try_from(a.bytes())?, Element::U32)?;
                    Ok(Node { op: Operation::Edma(op), after: vec![] })
                })
                .collect::<Result<Vec<_>>>()?;
            let program = session.prepare(|_| Ok(nodes))?;
            session.verify_program(&program)?;
            Ok(program)
        })
        .collect()
}

fn run_checked(session: &mut DagSession, program: &PreparedDag, guard: Guard) -> Result<()> {
    guard()?;
    let r = session.run(program)?;
    if r.mme_patched != 0 || r.mme_skipped != 0 || r.mme_passthrough != 0 {
        return Err("unexpected matrix work during a Direct prefix copy".into());
    }
    Ok(())
}

impl Parking {
    fn prepare(session: &mut DagSession, rows: Rows, live: &[Span], plan: ParkPlan, guard: Guard) -> Result<Self> {
        let (chunk_bytes, _) = rows.chunk_bytes()?;
        let state_bytes = slot_bytes(live);
        let tiles = rows.chunk_rows / plan.tile.max(1);
        if plan.slots == 0
            || plan.state_bytes != state_bytes
            || plan.ring_bytes != 0
            || tiles == 0
            || !plan.cap_tiles.is_multiple_of(tiles)
        {
            return Err("the parking plan is not this engine's".into());
        }
        guard()?;
        let arena = session.alloc_hbm(plan.bytes())?.span();
        let at = SlotLayout { base: arena.address(), plan };
        let mut chunks = Vec::with_capacity(plan.slots as usize);
        let mut state = Vec::with_capacity(plan.slots as usize);
        for i in 0..plan.slots as usize {
            let mut per = Vec::new();
            for c in 0..plan.cap_tiles / tiles {
                guard()?;
                let parts = chunk_pieces(&at, arena, &rows, i, c)?;
                per.push([chunk_copies(session, &parts, true)?, chunk_copies(session, &parts, false)?]);
            }
            chunks.push(per);
            let slot = at.slot_addr(i)? - arena.address();
            let parts = pieces(live, arena.subspan(slot + at.state_off(), state_bytes)?, 1)?;
            state.push([copy(session, &parts[0], true)?, copy(session, &parts[0], false)?]);
        }
        Ok(Self { tier: ParkTier::new(arena.address(), plan, true, 0, false), rows, chunks, state, chunk_bytes, state_bytes })
    }

    fn programs(&self) -> impl Iterator<Item = &PreparedDag> {
        self.chunks.iter().flatten().flatten().flatten().chain(self.state.iter().flatten())
    }
}

/// A Direct engine as a parking site: its table, its kept slots and the parking copies.
struct DirectSite<'a> {
    session: &'a mut DagSession,
    table: &'a mut PrefixCache,
    slots: &'a [Slot],
    chunks: &'a [Vec<[Vec<PreparedDag>; 2]>],
    state: &'a [[PreparedDag; 2]],
    rows: &'a Rows,
    chunk_bytes: u64,
    state_bytes: u64,
    guard: Guard<'a>,
}

/// The chunks of `chunk_rows` rows that hold the rows of the `tile`-row tiles `from .. to`. A copy
/// of them moves more rows than asked only at the two ends: below `from`, rows the two places
/// already share (`pk_save_first`, `pk_restore_from`), and past `to`, rows nothing that the copy
/// describes reads (a prefill writes them again before a later row reads them).
// TODO(rusty-bends-overhaul): the chunks cover the tiles, and start no later than `from`'s chunk.
fn chunk_range(tile: u64, chunk_rows: u64, from: u64, to: u64) -> std::ops::Range<usize> {
    let tiles = (chunk_rows / tile.max(1)).max(1);
    (from / tiles) as usize..to.div_ceil(tiles) as usize
}

impl DirectSite<'_> {
    fn chunk_range(&self, from: u64, to: u64) -> std::ops::Range<usize> {
        chunk_range(self.table.tile(), self.rows.chunk_rows, from, to)
    }

    /// Runs the copies of `slot`'s chunks `range` (`save`: out to it), and reports the bytes.
    fn copy_rows(&mut self, slot: usize, range: std::ops::Range<usize>, save: bool) -> Result<u64> {
        let chunks = self.chunks;
        let programs = chunks.get(slot).and_then(|c| c.get(range.clone())).ok_or("rows past a parking slot")?;
        for per in programs {
            for program in &per[usize::from(!save)] {
                run_checked(self.session, program, self.guard)?;
            }
        }
        Ok(range.len() as u64 * self.chunk_bytes * self.rows.caches.len() as u64)
    }

    /// Runs one of the engine's slot copies (`save`: the live state into slot `i`).
    fn copy_kept(&mut self, i: usize, save: bool) -> Result<()> {
        let slots = self.slots;
        let slot = slots.get(i).ok_or("invalid Direct prefix slot")?;
        run_checked(self.session, if save { &slot.save } else { &slot.restore }, self.guard)
    }

    /// Runs the copy of the live state out to parking slot `slot` (`save`) or back.
    fn copy_state(&mut self, slot: usize, save: bool) -> Result<()> {
        let state = self.state;
        let pair = state.get(slot).ok_or("no such parking slot")?;
        run_checked(self.session, &pair[usize::from(!save)], self.guard)
    }
}

fn stats(t0: Instant, bytes: u64, ranges: u64) -> HbmCopyStats {
    let s = t0.elapsed().as_secs_f64();
    HbmCopyStats { edma: true, bytes, ranges, commands: ranges, wait_s: s, wall_s: s, ..HbmCopyStats::default() }
}

impl ParkSite for DirectSite<'_> {
    fn table(&self) -> &PrefixCache {
        self.table
    }

    fn table_mut(&mut self) -> &mut PrefixCache {
        self.table
    }

    fn row_tiles(&self) -> u64 {
        self.rows.chunks * (self.rows.chunk_rows / self.table.tile().max(1))
    }

    // The live state is the way between a kept slot and a parking slot. Nothing reads it before
    // the request's plan has put its own resume state there (a request that resumes nowhere
    // reads no ring row it has not written).
    fn park(&mut self, slot: usize, from: u64, to: u64, kept: usize) -> std::result::Result<HbmCopyStats, String> {
        (|| -> Result<HbmCopyStats> {
            let t0 = Instant::now();
            let range = self.chunk_range(from, to);
            let ranges = range.len() as u64 * self.rows.caches.len() as u64 + 1;
            self.copy_kept(kept, false)?;
            let bytes = self.copy_rows(slot, range, true)?;
            self.copy_state(slot, true)?;
            Ok(stats(t0, bytes + self.state_bytes, ranges))
        })()
        .map_err(|e| e.to_string())
    }

    fn unpark(
        &mut self,
        slot: usize,
        from: u64,
        to: u64,
        kept: Option<usize>,
        _ring: bool,
    ) -> std::result::Result<HbmCopyStats, String> {
        (|| -> Result<HbmCopyStats> {
            let t0 = Instant::now();
            let range = self.chunk_range(from, to);
            let mut ranges = range.len() as u64 * self.rows.caches.len() as u64;
            let mut bytes = self.copy_rows(slot, range, false)?;
            if let Some(k) = kept {
                self.copy_state(slot, false)?;
                self.copy_kept(k, true)?;
                bytes += self.state_bytes;
                ranges += 1;
            }
            Ok(stats(t0, bytes, ranges))
        })()
        .map_err(|e| e.to_string())
    }
}

/// Bytes of one copy of `live`.
pub(super) fn slot_bytes(live: &[Span]) -> u64 {
    live.iter().map(|s| s.bytes()).sum()
}

// TODO(rusty-bends-overhaul): the slots are disjoint parts of the pool, no slot overlaps the
// live state, and a slot's pieces cover the live spans once, in order.
fn pieces(live: &[Span], pool: Span, count: u64) -> Result<Vec<Vec<[Span; 2]>>> {
    let bytes = slot_bytes(live);
    let aligned = |s: Span| s.address().is_multiple_of(CACHE_LINE) && s.bytes().is_multiple_of(CACHE_LINE);
    if bytes == 0
        || bytes.checked_mul(count) != Some(pool.bytes())
        || !aligned(pool)
        || live.iter().any(|&s| s.bytes() == 0 || !aligned(s) || s.overlaps(pool))
    {
        return Err("invalid Direct prefix allocation".into());
    }
    (0..count)
        .map(|n| {
            let mut at = n * bytes;
            live.iter()
                .map(|&from| {
                    let to = pool.subspan(at, from.bytes())?;
                    at += from.bytes();
                    Ok([from, to])
                })
                .collect()
        })
        .collect()
}

fn copy(session: &mut DagSession, pieces: &[[Span; 2]], save: bool) -> Result<PreparedDag> {
    let nodes = pieces
        .iter()
        .map(|&[live, kept]| {
            let (from, to) = if save { (live, kept) } else { (kept, live) };
            // A copy of bytes: the state may mix formats.
            let op = EdmaTransfer::linear(from, to, u32::try_from(from.bytes())?, Element::U32)?;
            Ok(Node { op: Operation::Edma(op), after: vec![] })
        })
        .collect::<Result<Vec<_>>>()?;
    let program = session.prepare_edma_pipeline_host_clear(|_| Ok(nodes))?;
    if program.uses_compact_mme() || program.edma_workers() == 0 || program.increments() == 0 {
        return Err("invalid Direct prefix transfer".into());
    }
    session.verify_program(&program)?;
    Ok(program)
}

impl Snapshots {
    /// No reuse.
    pub(super) fn off() -> Self {
        Self { table: PrefixCache::off(), slots: Vec::new(), park: None }
    }

    #[cfg(test)]
    pub(super) fn of_table(table: PrefixCache) -> Self {
        Self { table, slots: Vec::new(), park: None }
    }

    #[cfg(test)]
    pub(super) fn table(&mut self) -> &mut PrefixCache {
        &mut self.table
    }

    /// Allocate a slot for each position `table` keeps, and prepare its copies of `live`.
    pub(super) fn prepare(session: &mut DagSession, table: PrefixCache, live: &[Span], guard: Guard) -> Result<Self> {
        let count = table.slot_count();
        if count == 0 {
            return Ok(Self::off());
        }
        guard()?;
        let pool = session.alloc_hbm(slot_bytes(live) * count)?;
        let mut slots = Vec::with_capacity(count as usize);
        for pieces in pieces(live, pool.span(), count)? {
            guard()?;
            slots.push(Slot { save: copy(session, &pieces, true)?, restore: copy(session, &pieces, false)? });
        }
        Ok(Self { table, slots, park: None })
    }

    /// Add prefix parking on an arena of `plan`, for the append-only `rows` beside the `live`
    /// state the slots copy.
    pub(super) fn with_parking(
        mut self,
        session: &mut DagSession,
        rows: Rows,
        live: &[Span],
        plan: ParkPlan,
        guard: Guard,
    ) -> Result<Self> {
        if self.slots.is_empty() || plan.tile != self.table.tile() || slot_bytes(live) != plan.state_bytes {
            return Err("prefix parking needs the kept positions it was planned with".into());
        }
        self.park = Some(Parking::prepare(session, rows, live, plan, guard)?);
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        eprintln!(
            "[gaudium] prefix park: {} slot(s) of {} rows ({:.2} GiB each: rows {:.2}, state {:.2}), copies by eDMA programs prepared at load",
            plan.slots,
            plan.slot_rows(),
            gib(plan.slot_bytes),
            gib(plan.slot_bytes - plan.state_bytes),
            gib(plan.state_bytes),
        );
        Ok(self)
    }

    pub(super) fn stats(&self) -> Option<PrefixStats> {
        self.table.enabled().then(|| self.table.stats())
    }

    /// What parking did for the last request (`None`: this load parks nothing).
    pub(super) fn park_last(&self) -> Option<ParkReport> {
        self.park.as_ref().map(|p| p.tier.last())
    }

    pub(super) fn verify(&self, session: &mut DagSession) -> Result<()> {
        for slot in &self.slots {
            session.verify_program(&slot.save)?;
            session.verify_program(&slot.restore)?;
        }
        for program in self.park.iter().flat_map(Parking::programs) {
            session.verify_program(program)?;
        }
        Ok(())
    }

    fn run(&self, session: &mut DagSession, index: usize, save: bool, guard: Guard) -> Result<()> {
        let slot = self.slots.get(index).ok_or("invalid Direct prefix slot")?;
        run_checked(session, if save { &slot.save } else { &slot.restore }, guard)
    }

    /// Prefix parking before the plan: the held prompt goes to a parking slot when this request
    /// drops it, and a parked prompt this one starts like comes back when it resumes further
    /// than what the card holds. Returns what [`PrefixCache::plan_from`] takes after a restore.
    fn unpark(
        &mut self,
        session: &mut DagSession,
        prompt: &[i32],
        images: &[ImageId],
        wanted: bool,
        guard: Guard,
    ) -> Result<Option<(u64, u64)>> {
        let Some(p) = self.park.as_mut() else {
            return Ok(None);
        };
        let mut site = DirectSite {
            session,
            table: &mut self.table,
            slots: &self.slots,
            chunks: &p.chunks,
            state: &p.state,
            rows: &p.rows,
            chunk_bytes: p.chunk_bytes,
            state_bytes: p.state_bytes,
            guard,
        };
        p.tier.begin_request(&mut site, prompt, images, wanted, false)?;
        Ok(p.tier.restore_request(&mut site, prompt, images, wanted, false)?)
    }

    /// Plan a request and bring the state of its resume position back.
    // TODO(rusty-bends-overhaul): only an exact strict prefix is reused, and at least one row of
    // the prompt runs again: the first pick needs its readout.
    pub(super) fn begin(
        &mut self,
        session: &mut DagSession,
        prompt: &[i32],
        images: &[ImageId],
        wanted: bool,
        guard: Guard,
    ) -> Result<Plan> {
        if self.slots.is_empty() {
            return Ok(Plan::default());
        }
        let restored = self.unpark(session, prompt, images, wanted, guard)?;
        let plan = self.table.plan_from(prompt, images, wanted, false, restored);
        if plan.resume >= prompt.len() as u64
            || (plan.resume > 0) != plan.resume_slot.is_some()
            || plan.resume > 0 && (!wanted || plan.resume >= plan.lcp)
        {
            return Err("invalid Direct prefix match".into());
        }
        if let Some(index) = plan.resume_slot {
            self.run(session, index, false, guard)?;
        }
        Ok(plan)
    }

    /// The prompt is drained up to `rows`: keep the state there if the plan asks for it.
    pub(super) fn capture(&self, session: &mut DagSession, plan: &Plan, rows: u64, guard: Guard) -> Result<()> {
        let tile = self.table.tile().max(1);
        match plan.capture_at(rows / tile).filter(|_| rows.is_multiple_of(tile)) {
            Some(index) => self.run(session, index, true, guard),
            None => Ok(()),
        }
    }

    /// A cancelled prompt pass, drained after `rows` rows: keep them, and the state behind them,
    /// for the request that asks again. The live state must still be the one at `rows`.
    // TODO(rusty-bends-overhaul): a slot becomes readable only behind its finished copy.
    pub(super) fn stopped(
        &mut self,
        session: &mut DagSession,
        prompt: &[i32],
        images: &[ImageId],
        rows: u64,
        guard: Guard,
    ) -> Result<()> {
        let tiles = rows / self.table.tile().max(1);
        self.table.tiles_done(prompt, images, tiles);
        self.table.prefill_end(prompt, images, rows);
        if let Some(index) = self.table.keep_stop(prompt, images) {
            self.run(session, index, true, guard)?;
            self.table.tiles_done(prompt, images, tiles);
        }
        self.table.request_end(true, rows);
        Ok(())
    }

    /// The request ran its whole prompt and wrote no row at or past `written`.
    pub(super) fn finished(&mut self, prompt: &[i32], images: &[ImageId], written: u64) {
        if self.table.enabled() {
            let rows = prompt.len() as u64;
            self.table.tiles_done(prompt, images, rows / self.table.tile());
            self.table.prefill_end(prompt, images, rows);
            self.table.request_end(true, written);
        }
    }

    /// The request failed: its rows and slots may be partly written.
    pub(super) fn failed(&mut self) {
        self.table.request_end(false, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    #[test]
    fn slots_are_disjoint_copies_of_every_live_span() {
        let (a, b) = (4096, 128 * 7);
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 20).unwrap();
        let live = [arena.persistent(a, CACHE_LINE).unwrap(), arena.persistent(b, CACHE_LINE).unwrap()];
        let pool = arena.persistent(3 * (a + b), CACHE_LINE).unwrap();
        let slots = pieces(&live, pool, 3).unwrap();
        let mut end = pool.address();
        for slot in &slots {
            assert_eq!(slot.len(), live.len());
            for (&[from, to], &want) in slot.iter().zip(&live) {
                assert_eq!((from.address(), from.bytes()), (want.address(), want.bytes()));
                assert_eq!((to.address(), to.bytes()), (end, from.bytes()));
                end += to.bytes();
            }
        }
        assert_eq!(end, pool.address() + pool.bytes());
        assert!(pieces(&live, pool, 2).is_err());
        assert!(pieces(&[], pool, 3).is_err());
        assert!(pieces(&[live[0], pool.subspan(0, b).unwrap()], pool, 3).is_err());
    }

    // ---- parking ----

    use super::park_tier::{plan as park_tier_plan, ParkGeometry};

    const TILE: u64 = 4;
    const CHUNK: u64 = 8;
    const CHUNKS: u64 = 16;
    const ROWS: u64 = CHUNK * CHUNKS;

    /// The state after the first `k` tokens of `prompt`, and the K/V row of token `p`, as a
    /// prefill from scratch writes them.
    fn state(prompt: &[i32], k: usize) -> u64 {
        prompt[..k].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &t| (h ^ t as u64).wrapping_mul(0x100_0000_01b3))
    }
    fn row(prompt: &[i32], p: usize) -> u64 {
        !state(prompt, p + 1)
    }

    /// A Direct engine's state, as the copies of [`DirectSite`] move it: rows by whole chunks,
    /// the kept state through the live state.
    struct Dev {
        rows: Vec<u64>,
        kept: Vec<u64>,
        live: u64,
        park_rows: Vec<Vec<u64>>,
        park_state: Vec<u64>,
        /// Chunks a copy moves before it fails (`None`: none fails).
        fail_after: Option<usize>,
        copies: u64,
    }

    struct Site<'a> {
        dev: &'a mut Dev,
        table: &'a mut PrefixCache,
    }

    impl Site<'_> {
        fn chunks(&mut self, slot: usize, from: u64, to: u64, save: bool) -> std::result::Result<u64, String> {
            let range = chunk_range(TILE, CHUNK, from, to);
            for (n, c) in range.clone().enumerate() {
                if self.dev.fail_after == Some(n) {
                    return Err("copy failed".into());
                }
                let rows = c * CHUNK as usize..(c + 1) * CHUNK as usize;
                let park = self.dev.park_rows[slot].get_mut(rows.clone()).ok_or("past the slot")?;
                if save {
                    park.copy_from_slice(&self.dev.rows[rows]);
                } else {
                    self.dev.rows[rows].copy_from_slice(park);
                }
            }
            self.dev.copies += 1;
            Ok(range.len() as u64 * CHUNK)
        }
    }

    impl ParkSite for Site<'_> {
        fn table(&self) -> &PrefixCache {
            self.table
        }
        fn table_mut(&mut self) -> &mut PrefixCache {
            self.table
        }
        fn row_tiles(&self) -> u64 {
            ROWS / TILE
        }
        fn park(&mut self, slot: usize, from: u64, to: u64, kept: usize) -> std::result::Result<HbmCopyStats, String> {
            self.dev.live = self.dev.kept[kept];
            let bytes = self.chunks(slot, from, to, true)?;
            self.dev.park_state[slot] = self.dev.live;
            Ok(HbmCopyStats { bytes, ..HbmCopyStats::default() })
        }
        fn unpark(
            &mut self,
            slot: usize,
            from: u64,
            to: u64,
            kept: Option<usize>,
            _ring: bool,
        ) -> std::result::Result<HbmCopyStats, String> {
            let bytes = self.chunks(slot, from, to, false)?;
            if let Some(k) = kept {
                self.dev.live = self.dev.park_state[slot];
                self.dev.kept[k] = self.dev.live;
            }
            Ok(HbmCopyStats { bytes, ..HbmCopyStats::default() })
        }
    }

    struct Engine {
        table: PrefixCache,
        tier: ParkTier,
        dev: Dev,
        seed: u64,
    }

    impl Engine {
        fn new(kept: u64, park_slots: u64, slot_rows: u64) -> Self {
            let g = ParkGeometry {
                caches: 2,
                heads: 1,
                row_bytes: 64,
                uniform_rows: true,
                tile: TILE,
                state_bytes: 128,
                ring_bytes: 0,
            };
            let one = park_tier_plan(&crate::prefix_park::Config { bytes: u64::MAX, rows: slot_rows, copy: Default::default() }, &g, 1, kept, 0, None).unwrap();
            let asked = crate::prefix_park::Config { bytes: park_slots * one.slot_bytes, rows: slot_rows, copy: Default::default() };
            let plan = match park_slots {
                0 => ParkPlan { slots: 0, ..one },
                _ => park_tier_plan(&asked, &g, 1, kept, 0, None).unwrap(),
            };
            assert_eq!(plan.slots, park_slots);
            Self {
                table: PrefixCache::new(TILE, kept, 128, true, 0),
                tier: ParkTier::new(1 << 40, plan, true, 0, false),
                dev: Dev {
                    rows: vec![0; ROWS as usize],
                    kept: vec![0; kept as usize],
                    live: 0,
                    park_rows: vec![vec![0; plan.slot_rows() as usize]; park_slots as usize],
                    park_state: vec![0; park_slots as usize],
                    fail_after: None,
                    copies: 0,
                },
                seed: 0x9e37_79b9_7f4a_7c15,
            }
        }

        fn noise(&mut self) -> u64 {
            self.seed ^= self.seed << 13;
            self.seed ^= self.seed >> 7;
            self.seed ^= self.seed << 17;
            self.seed
        }

        /// One request, as [`Snapshots`] and a prompt pass run it: park and restore, plan,
        /// restore the resume state, prefill, keep, generate `gen` rows; `cancel_at`: the prefill
        /// stops after that many rows. Asserts that every row and the state the request starts
        /// from are the ones a prefill from scratch writes. Returns the rows it took over, or
        /// `None` when a copy failed (the request fails, as the engine's does).
        fn request(&mut self, prompt: &[i32], wanted: bool, gen: usize, cancel_at: Option<usize>) -> Option<u64> {
            let n = prompt.len();
            let mut site = Site { dev: &mut self.dev, table: &mut self.table };
            let restored = self
                .tier
                .begin_request(&mut site, prompt, &[], wanted, false)
                .and_then(|_| self.tier.restore_request(&mut site, prompt, &[], wanted, false));
            let restored = match restored {
                Ok(r) => r,
                Err(_) => {
                    // `Snapshots::failed`
                    self.table.request_end(false, 0);
                    return None;
                }
            };
            let plan = self.table.plan_from(prompt, &[], wanted, false, restored);
            assert!(plan.resume < n as u64);
            assert_eq!(plan.resume > 0, plan.resume_slot.is_some());
            assert!(plan.resume == 0 || (wanted && plan.resume < plan.lcp));
            let resume = plan.resume as usize;
            if let Some(s) = plan.resume_slot {
                self.dev.live = self.dev.kept[s];
            }
            // what the request takes over is what a prefill from scratch writes
            if resume > 0 {
                assert_eq!(self.dev.live, state(prompt, resume), "resumed state at {resume}");
            }
            for p in 0..resume {
                assert_eq!(self.dev.rows[p], row(prompt, p), "row {p} of a resume at {resume}");
            }
            let end = cancel_at.map_or(n, |c| c.clamp(resume, n));
            for p in resume..end {
                self.dev.rows[p] = row(prompt, p);
                self.dev.live = state(prompt, p + 1);
                if (p + 1) as u64 % TILE == 0 {
                    if let Some(s) = plan.capture_at((p + 1) as u64 / TILE) {
                        self.dev.kept[s] = self.dev.live;
                    }
                }
            }
            if end < n {
                // `Snapshots::stopped`
                let tiles = end as u64 / TILE;
                self.table.tiles_done(prompt, &[], tiles);
                self.table.prefill_end(prompt, &[], end as u64);
                if let Some(s) = self.table.keep_stop(prompt, &[]) {
                    self.dev.kept[s] = self.dev.live;
                    self.table.tiles_done(prompt, &[], tiles);
                }
                self.table.request_end(true, end as u64);
                return Some(plan.resume);
            }
            // generation writes rows past the prompt, and the live state, with what no prefill
            // of any prompt writes
            let written = (n + gen).min(ROWS as usize);
            for p in n..written {
                self.dev.rows[p] = self.noise();
            }
            self.dev.live = self.noise();
            // `Snapshots::finished`
            self.table.tiles_done(prompt, &[], n as u64 / TILE);
            self.table.prefill_end(prompt, &[], n as u64);
            self.table.request_end(true, written as u64);
            Some(plan.resume)
        }
    }

    #[test]
    fn a_side_request_no_longer_costs_the_main_conversation_its_prompt() {
        let mut e = Engine::new(4, 2, 64);
        let main: Vec<i32> = (1..=60).collect();
        assert_eq!(e.request(&main, true, 5, None), Some(0));
        let kept = e.table.kept_rows();
        assert!(kept >= 40);
        // a title request: nothing in common
        let side: Vec<i32> = (900..910).collect();
        assert_eq!(e.request(&side, true, 3, None), Some(0));
        assert!(e.tier.last().parked);
        // the next turn of the main conversation comes back from its parking slot
        let mut next = main.clone();
        next.extend(500..520);
        let reused = e.request(&next, true, 5, None).unwrap();
        assert!(e.tier.last().restored);
        assert_eq!(reused, kept, "the last kept position of the main prompt");
        let s = e.tier.stats();
        assert_eq!((s.parks, s.restores, s.entries), (1, 1, 1));
        // without parking the same turn reads its prompt again
        let mut off = Engine::new(4, 0, 64);
        off.request(&main, true, 5, None);
        off.request(&side, true, 3, None);
        assert_eq!(off.request(&next, true, 5, None), Some(0));
    }

    #[test]
    fn alternating_conversations_resume_exactly_what_a_cold_prefill_writes() {
        for (kept, parked, slot_rows, seed) in [(4, 2, 64, 1u64), (2, 1, 32, 2), (8, 3, 128, 3), (4, 4, 16, 4)] {
            let mut e = Engine::new(kept, parked, slot_rows);
            let mut rng = seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1;
            let mut next = |m: u64| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng % m
            };
            let system: Vec<i32> = (1..=9).collect();
            let mut talks: Vec<Vec<i32>> = (0..3).map(|i| [system.clone(), vec![100 * (i + 1)]].concat()).collect();
            let (mut hits, mut restores) = (0, 0);
            for _ in 0..600 {
                let pick = next(5) as usize;
                let wanted = next(10) != 0;
                let cancel = (next(8) == 0).then(|| next(ROWS) as usize);
                let gen = next(6) as usize;
                let prompt = if pick < talks.len() {
                    // the conversation's next turn: its prompt, the reply, the new message
                    let t = &mut talks[pick];
                    for _ in 0..1 + next(12) {
                        t.push(1000 + next(50) as i32);
                    }
                    if t.len() + 8 >= ROWS as usize {
                        *t = [system.clone(), vec![100 * (pick as i32 + 1)]].concat();
                    }
                    t.clone()
                } else {
                    // a short side request, sometimes with the same system prompt
                    let mut p = if next(2) == 0 { system.clone() } else { vec![] };
                    for _ in 0..1 + next(10) {
                        p.push(2000 + next(50) as i32);
                    }
                    p
                };
                if next(40) == 0 {
                    e.dev.fail_after = Some(next(3) as usize);
                }
                let r = e.request(&prompt, wanted, gen, cancel);
                e.dev.fail_after = None;
                hits += u64::from(r.is_some_and(|r| r > 0));
                restores += u64::from(e.tier.last().restored);
                let s = e.tier.stats();
                assert!(s.entries <= parked && s.evictions <= s.parks && s.restores <= s.parks + s.restores);
            }
            assert!(hits > 100 && restores > 10, "{hits} hits, {restores} restores");
        }
    }

    #[test]
    fn a_copy_that_fails_leaves_nothing_to_resume_from() {
        let mut e = Engine::new(4, 2, 64);
        let main: Vec<i32> = (1..=60).collect();
        let side: Vec<i32> = (900..910).collect();
        let mut next = main.clone();
        next.extend(500..520);
        e.request(&main, true, 5, None);
        // the park fails after one chunk: the request fails, the slot holds nothing
        e.dev.fail_after = Some(1);
        assert_eq!(e.request(&side, true, 3, None), None);
        e.dev.fail_after = None;
        assert_eq!(e.tier.stats().entries, 0);
        assert_eq!(e.table.stats().held_positions, 0);
        // so the main turn reads its prompt again, and still parks and comes back after that
        assert_eq!(e.request(&next, true, 5, None), Some(0));
        e.request(&side, true, 3, None);
        assert!(e.tier.last().parked);
        // a restore that fails in the middle: the table forgets the rows it overwrote
        e.dev.fail_after = Some(2);
        let mut third = next.clone();
        third.extend(600..610);
        assert_eq!(e.request(&third, true, 5, None), None);
        e.dev.fail_after = None;
        assert_eq!(e.table.stats().held_positions, 0);
        assert_eq!(e.tier.stats().entries, 0);
        assert_eq!(e.request(&third, true, 5, None), Some(0));
    }

    #[test]
    fn chunks_cover_the_tiles_a_copy_asks_for() {
        for tile in [1u64, 2, 4, 8] {
            let tiles = CHUNK / tile;
            for from in 0..20 {
                for to in from..20 {
                    let r = chunk_range(tile, CHUNK, from, to);
                    assert!(r.start as u64 * tiles <= from);
                    assert!(r.end as u64 * tiles >= to);
                    assert!(r.end as u64 * tiles < to + tiles);
                    assert!(from - r.start as u64 * tiles < tiles);
                }
            }
        }
    }

    #[test]
    fn parking_slots_hold_whole_chunks_apart_from_each_other_and_the_caches() {
        let chunk = 64 * 1024u64;
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 30).unwrap();
        let caches: Vec<Span> = (0..3).map(|_| arena.persistent(4 * chunk, CACHE_LINE).unwrap()).collect();
        let live = [arena.persistent(8192, CACHE_LINE).unwrap(), arena.persistent(4096, CACHE_LINE).unwrap()];
        let rows = Rows { caches: caches.clone(), chunks: 4, chunk_rows: 1024 };
        assert_eq!(rows.chunk_bytes().unwrap(), (chunk, 64));
        let ask = crate::prefix_park::Config { bytes: 1 << 30, rows: 1500, copy: Default::default() };
        let plan = park_plan(&ask, &rows, 256, slot_bytes(&live), 4, 0, None).unwrap();
        assert_eq!(plan.slot_rows(), 2048, "rows asked, in whole chunks");
        assert_eq!(plan.runs, 3);
        assert_eq!(plan.slot_bytes, 2 * 3 * chunk + 12288);
        let few = crate::prefix_park::Config { bytes: 3 * plan.slot_bytes + 1, ..ask };
        let plan = park_plan(&few, &rows, 256, slot_bytes(&live), 4, 0, None).unwrap();
        assert_eq!(plan.slots, 3);
        let pool = arena.persistent(plan.bytes(), CACHE_LINE).unwrap();
        let at = SlotLayout { base: pool.address(), plan };
        let mut seen: Vec<Span> = Vec::new();
        for slot in 0..3 {
            let start = at.slot_addr(slot).unwrap();
            for c in 0..2 {
                for (r, [from, to]) in chunk_pieces(&at, pool, &rows, slot, c).unwrap().into_iter().enumerate() {
                    assert_eq!(from, caches[r].subspan(c * chunk, chunk).unwrap());
                    assert!(to.address() >= start && to.address() + to.bytes() <= start + at.state_off());
                    assert!(to.address().is_multiple_of(CACHE_LINE) && to.bytes() == chunk);
                    assert!(caches.iter().chain(&live).all(|s| !s.overlaps(to)));
                    assert!(seen.iter().all(|s| !s.overlaps(to)));
                    seen.push(to);
                }
            }
            // a chunk past the slot has no place in it
            assert!(chunk_pieces(&at, pool, &rows, slot, 2).is_err());
            let state = pool.subspan(start - pool.address() + at.state_off(), plan.state_bytes).unwrap();
            assert!(seen.iter().all(|s| !s.overlaps(state)));
            assert_eq!(pieces(&live, state, 1).unwrap()[0].len(), 2);
        }
        assert!(chunk_pieces(&at, pool, &rows, 3, 0).is_err());
        // caches of two sizes, or chunks that hold no whole rows, are refused
        let odd = Rows { caches: vec![caches[0], caches[1].subspan(0, 2 * chunk).unwrap()], ..rows.clone() };
        assert!(odd.chunk_bytes().is_err());
        assert!(Rows { chunk_rows: 1000, ..rows.clone() }.chunk_bytes().is_err());
        assert!(Rows { caches: vec![caches[0], caches[0]], ..rows.clone() }.chunk_bytes().is_err());
        assert!(rows.geometry(384, 0).is_err());
    }

    #[test]
    fn copies_split_every_piece_once_and_in_order() {
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 32).unwrap();
        let big = 3 * LARGEST_COPY + 4096;
        let a = arena.persistent(big, CACHE_LINE).unwrap();
        let b = arena.persistent(big, CACHE_LINE).unwrap();
        let c = arena.persistent(4096, CACHE_LINE).unwrap();
        let d = arena.persistent(4096, CACHE_LINE).unwrap();
        for save in [true, false] {
            let copies = split_copies(&[[a, b], [c, d]], save).unwrap();
            assert_eq!(copies.len(), 5);
            let (from, to) = if save { (a, b) } else { (b, a) };
            let mut at = 0;
            for &(x, y) in &copies[..4] {
                assert!(x.bytes() <= LARGEST_COPY && x.bytes() == y.bytes());
                assert_eq!((x.address(), y.address()), (from.address() + at, to.address() + at));
                at += x.bytes();
            }
            assert_eq!(at, big);
            assert_eq!(copies[4], if save { (c, d) } else { (d, c) });
        }
        assert!(split_copies(&[[a, c]], true).is_err());
    }
}
