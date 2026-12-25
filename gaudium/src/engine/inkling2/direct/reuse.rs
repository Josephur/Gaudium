//! Prompt reuse of Inkling 2 Direct on the shared Direct prefix code (`engine/direct_prefix.rs`):
//! this file describes the family's state and sizes the positions a load keeps.
//!
//! - The global applications' K/V rows are only appended: they stay where the prefill wrote them.
//! - The sliding applications' rings and every short convolution's history are overwritten by later
//!   rows: a kept position holds a copy of all of them.
//! - Positions are a widest prompt tile apart. The next tile depends on its position and the rows
//!   left alone (`plan::tile_rows`, `plan::tile_at`), so a resumed prompt runs the tiles a cold one
//!   runs from there.
//!
//! Which buffers those are, and how large, is the load's own plan's: no count, width or tile is
//! stated here.
use super::plan::{self, class, Class, Place, Plan, MIN_TILE};
use crate::engine::direct_files::{self, Contents, Disk};
use crate::engine::direct_host::{LaneRows, SavedRows};
use crate::engine::direct_prefix::{self, Compact, Kept, Rows, Snapshots};
use crate::engine::inkling2::IkDims;
use crate::engine::qwen3::park_tier::ParkReport;
use crate::engine::qwen3::prefix_cache::{ImageId, Plan as Reused, PrefixCache, PrefixStats, Reuse};
use crate::engine::EngineConfig;
use crate::prompt_store::{Config, Key, Store, FLAG_DIR};
use g2cf_exec::arena::{Arena, Span};
use g2cf_exec::runtime::dag::{DagSession, ResidentBuffer};
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, String>;
/// Asked before every use of the card.
type Guard<'a> = &'a dyn Fn() -> Result<()>;

const WHAT: &str = "Inkling 2 Direct";

/// Rows a value cache permutes among each other (`VPERM` and `VPERM8` in `kernels/tpc/ik_common.h`).
fn block(d: &IkDims) -> u64 {
    if d.kv_fp8 { 256 } else { 128 }
}

/// Rows between two positions a request can resume at.
// TODO(rusty-bends-overhaul): a position is the end of a prompt tile of a cold read, and never
// inside a block of permuted value rows.
pub(super) fn interval(d: &IkDims, tile: u64) -> u64 {
    tile.max(block(d))
}

/// What one prompt tile leaves for the next: everything a request can go on from.
pub(super) struct State {
    /// The rings and histories, by address.
    live: Vec<Span>,
    /// The same by name, as a file holds them: the addresses follow the context of the load.
    named: Vec<Span>,
    /// Rows of a group of a file: part of every load's interval.
    group: u64,
    rows: Rows,
    /// The caches of `rows` whose rows hold every head of a position ([`plan::heads_in_a_row`]).
    wide: Vec<Span>,
    heads: u64,
    block: u64,
    interval: u64,
    fp8_experts: bool,
    drafter: bool,
}

impl State {
    /// The state of the load `plan` describes, whose buffers lie at `at`: that of `place`, or of the
    /// buffers the prompts are read on.
    // TODO(rusty-bends-overhaul): the live spans and the append-only caches are every K/V and
    // history buffer of the plan, each in exactly one of the two.
    pub(super) fn of(d: &IkDims, plan: &Plan, at: &BTreeMap<String, Span>, place: Option<Place>) -> Result<Self> {
        let (mut live, mut caches, mut wide) = (vec![], vec![], vec![]);
        for name in plan.buffers.keys().filter(|n| plan::of(n).0 == place) {
            let to = match class(d, name) {
                Class::Cache | Class::Park => &mut caches,
                Class::Ring => &mut live,
                Class::Weight | Class::Act | Class::Kept => continue,
            };
            let span = *at.get(name).ok_or_else(|| format!("{WHAT}: {name} has no place"))?;
            to.push(span);
            if plan::heads_in_a_row(name) {
                wide.push(span);
            }
        }
        let named = live.clone();
        live.sort_by_key(|s| s.address());
        let held = if let Some(Place::Shelf(_)) = place { plan.keep.rows } else { plan.max_ctx };
        let rows = Rows { caches, chunks: plan::chunks(d, held), chunk_rows: d.chunk, compact: None };
        Ok(Self { live, named, group: interval(d, MIN_TILE), rows, wide, heads: d.nkv, block: block(d), interval: interval(d, plan.tile), fp8_experts: d.fp8_banks, drafter: d.drafter.is_some() })
    }

    /// The state before the card is opened: the sizes are the load's, the addresses are not.
    pub(super) fn planned(d: &IkDims, plan: &Plan) -> Result<Self> {
        const BASE: u64 = 0x1001_6000_8000_0000;
        let mut arena = Arena::hbm(BASE, 256 << 30).map_err(|e| e.to_string())?;
        let at = plan.buffers.iter().map(|(name, &bytes)| {
            Ok((name.clone(), arena.persistent(super::bind::up(bytes)?, super::bind::ALIGN).map_err(|e| e.to_string())?))
        });
        Self::of(d, plan, &at.collect::<Result<_>>()?, None)
    }

    /// The rows it appends to, and the rings and histories in the order of their names.
    pub(super) fn parts(&self) -> (&Rows, &[Span]) {
        (&self.rows, &self.named)
    }

    pub(super) fn interval(&self) -> u64 {
        self.interval
    }

    /// Where a copy of the rings and histories that starts at `to` has each of them.
    // TODO(rusty-bends-overhaul): the parts lie in `to` one behind the other, each as far from its start as
    // the live one from the first.
    pub(super) fn copied(&self, to: Span) -> Result<Vec<Span>> {
        let first = self.live.first().ok_or("a model without state")?.address();
        self.named.iter().map(|s| to.subspan(s.address() - first, s.bytes()).map_err(|e| e.to_string())).collect()
    }

    /// What host memory saves of a lane with this state, whose kept positions are `slots`.
    pub(super) fn lane_rows(&self, slots: &[Span]) -> Result<LaneRows> {
        Ok(LaneRows { rows: self.saved()?.into(), first: vec![], slots: slots.iter().map(|&s| self.copied(s)).collect::<Result<_>>()? })
    }

    /// Bytes of one kept position.
    pub(super) fn each(&self) -> u64 {
        direct_prefix::slot_bytes(&self.live)
    }

    /// What a load of `cfg` keeps beside `base` bytes of the rest of its plan on a card of `card`
    /// bytes (`None`: what is asked): [`direct_prefix::plan_kept`].
    pub(super) fn plan_kept(&self, cfg: &EngineConfig, base: u64, card: Option<u64>) -> Result<Kept> {
        direct_prefix::plan_kept(WHAT, cfg, &self.rows, self.interval, self.each(), base, card)
    }

    /// The append-only rows as host memory holds them: those of the caches that keep each head's by
    /// themselves, and those of the others.
    // TODO(rusty-bends-overhaul): the two hold every append-only cache once.
    fn saved(&self) -> Result<[SavedRows; 2]> {
        let (chunk, _) = self.rows.chunk_bytes().map_err(|e| e.to_string())?;
        let (wide, own): (Vec<Span>, Vec<Span>) = self.rows.caches.iter().partition(|c| self.wide.contains(c));
        let part = |caches, heads| SavedRows { caches, chunk_rows: self.rows.chunk_rows, heads, row_bytes: chunk / (heads * self.rows.chunk_rows), block: self.block };
        Ok([part(own, self.heads), part(wide, 1)])
    }

    /// The table of kept positions and the copies behind it, prepared at load. `hbm`: the load's
    /// allocation, in which the state lies.
    fn snapshots(&self, session: &mut DagSession, hbm: ResidentBuffer, kept: &Kept, guard: Guard) -> Result<Snapshots> {
        let mut made = || -> std::result::Result<Snapshots, Box<dyn std::error::Error>> {
            let live = Compact { live: &self.live, within: hbm.span() };
            let table = PrefixCache::new(self.interval, kept.slots, self.each(), true, 0);
            let mut s = Snapshots::prepare(session, table, &live, guard)?;
            if let Some(plan) = kept.park {
                s = s.with_parking(session, self.rows.clone(), &live, plan, guard)?;
            }
            Ok(s.with_host(session, &self.saved()?, &[hbm], guard)?.saving_behind(self.interval))
        };
        made().map_err(|e| format!("{WHAT} prompt reuse: {e}"))
    }

    /// What a file holds of a prompt: its rows in the global caches, and the rings and histories behind
    /// them.
    // TODO(rusty-bends-overhaul): loads of one checkpoint and tile write the same bytes for a prompt,
    // whatever their contexts.
    pub(super) fn contents(&self) -> Result<Contents> {
        Ok(Contents { rows: self.saved()?.into(), group: self.group, state: self.named.clone(), drafter: Vec::new() })
    }

    /// [`Self::contents`] of a lane that host memory saves as `lane`.
    pub(super) fn contents_of(&self, lane: LaneRows) -> Result<Contents> {
        Ok(Contents { state: lane.slots.into_iter().next().ok_or("a lane keeps no position")?, ..self.contents()? })
    }

    /// Prompts of this load on disk, keyed by all that decides the bytes behind a prompt tile but
    /// the tokens. `None`: `cfg` asks for none, or the load keeps no position to save.
    // TODO(rusty-bends-overhaul): two loads of one build with equal keys write the same bytes for
    // the same prompt.
    fn disk(&self, hbm: ResidentBuffer, cfg: &EngineConfig, plan: &Plan, kept: &Kept) -> Result<Option<Disk>> {
        let Some(store) = &cfg.prompt_store else { return Ok(None) };
        if kept.slots == 0 {
            eprintln!("[gaudium] saved prompts: off ({FLAG_DIR} needs a kept prompt position, and this load keeps none)");
            return Ok(None);
        }
        let made = || -> std::result::Result<Disk, Box<dyn std::error::Error>> {
            let of = self.contents()?;
            Disk::new(store, vec![self.store(store, &of, cfg, plan)?], vec![hbm], of)
        };
        made().map(Some).map_err(|e| format!("{WHAT} saved prompts: {e}"))
    }

    /// The files of a load with one lane or several, which write the same bytes for a prompt.
    pub(super) fn store(&self, store: &Config, of: &Contents, cfg: &EngineConfig, plan: &Plan) -> std::result::Result<Store, Box<dyn std::error::Error>> {
        let mut key = direct_files::identity("Inkling 2 Direct 2", &cfg.kernels_dir, &["GAUDIUM_DIRECT_", "GAUDIUM_IK_"], &cfg.model_dir)?;
        key.extend([
            ("prompt tiles", format!("{} rows, positions {} apart", plan.tile, self.interval)),
            ("weights", if self.fp8_experts { "BF16, FP8 experts" } else { "as the checkpoint stores them" }.into()),
            ("K/V", if self.block == 256 { "FP8" } else { "BF16" }.into()),
            ("drafter", if self.drafter { "the checkpoint's" } else { "none" }.into()),
            ("layout", of.layout()),
        ]);
        Ok(Store::new(store, Key(key)))
    }
}

fn tile_end(plan: &Reused, interval: u64, from: u64, len: u64) -> u64 {
    match direct_prefix::next_capture(plan, interval, from) {
        Some(at) if plan.stops > 0 => at.min(len),
        _ => len,
    }
}

/// Prompt reuse of one load as its server calls it: [`Self::admit`] before the first prompt tile,
/// [`Self::read`] after every one, and [`Self::stopped`] or [`Self::failed`] when the request ends
/// before its last. One request at a time.
pub(super) struct Prompts {
    kept: Snapshots,
    interval: u64,
    /// The request whose prompt is being read: its tokens, its marks (that of the dose first), what it reuses.
    reading: Option<(Vec<i32>, Vec<ImageId>, Reused)>,
}

impl Prompts {
    /// The kept positions, parking, host memory and disk store of a load, prepared at load.
    pub(super) fn open(s: &State, session: &mut DagSession, hbm: ResidentBuffer, cfg: &EngineConfig, plan: &Plan, kept: &Kept, guard: Guard) -> Result<Self> {
        let disk = s.disk(hbm, cfg, plan, kept)?;
        let kept = s.snapshots(session, hbm, kept, guard)?.with_disk(disk).map_err(|e| format!("{WHAT} saved prompts: {e}"))?;
        Ok(Self { kept, interval: s.interval, reading: None })
    }

    /// A request with this prompt starts: its state is on the card up to row `resume` of the
    /// result, where its first tile starts. `marks`: what its rows hold beside the tokens, the mark of the
    /// dose first, then the pictures'. `reuse`: whether it may start from an earlier prompt.
    pub(super) fn admit(&mut self, session: &mut DagSession, prompt: &[i32], marks: Vec<ImageId>, reuse: Reuse, guard: Guard) -> Result<Reused> {
        // (a request that ended without a word may have left half a state)
        self.dropped();
        let plan = self.kept.begin(session, prompt, &marks, reuse, guard).map_err(|e| {
            self.kept.failed();
            format!("{WHAT}: start from a kept prompt: {e}")
        })?;
        self.reading = Some((prompt.to_vec(), marks, plan.clone()));
        Ok(plan)
    }

    /// Where the tile that starts at row `from` ends at the latest: at the prompt's end, or, for one that is
    /// read ahead, at the next row a request may stop it at.
    // TODO(rusty-bends-overhaul): no tile of a prompt that is read ahead has more than `AHEAD_BLOCK` rows,
    // and every other prompt is read in the tiles it always was.
    pub(super) fn tile_end(&self, from: u64, len: u64) -> u64 {
        match &self.reading {
            Some((_, _, plan)) => tile_end(plan, self.interval, from, len),
            None => len,
        }
    }

    /// The tile of the rows `from .. to` is drained: keeps the state behind it where that is due.
    /// Behind the prompt's last row the request is done here: generation only writes further on.
    pub(super) fn read(&mut self, session: &mut DagSession, from: u64, to: u64, guard: Guard) -> Result<()> {
        let Some((prompt, _, plan)) = &self.reading else { return Err(format!("{WHAT}: a prompt tile without a request")) };
        let done = to == prompt.len() as u64;
        if let Err(e) = self.kept.drained(session, plan, from, to, true, guard) {
            self.failed();
            return Err(format!("{WHAT}: keep the prompt up to row {to}: {e}"));
        }
        if done {
            self.whole(to);
        }
        Ok(())
    }

    /// The prompt is read to its last row, `rows`.
    fn whole(&mut self, rows: u64) {
        if let Some((prompt, marks, _)) = self.reading.take() {
            self.kept.finished(&prompt, &marks, rows);
        }
    }

    /// The request was cancelled, its tiles drained up to row `rows`: keeps them for the request
    /// that asks again. After its prompt's last row there is nothing left to do.
    // TODO(rusty-bends-overhaul): the state is kept only at a position a cold read is resumed at.
    pub(super) fn stopped(&mut self, session: &mut DagSession, rows: u64, guard: Guard) -> Result<()> {
        let Some((prompt, marks, _)) = self.reading.take() else { return Ok(()) };
        let whole = rows.is_multiple_of(self.interval);
        self.kept.stopped(session, &prompt, &marks, rows, whole, guard).map(|_| ()).map_err(|e| {
            self.kept.failed();
            format!("{WHAT}: keep a cancelled prompt: {e}")
        })
    }

    /// The request failed, while its prompt was read or behind it: nothing the lane holds is kept.
    // TODO(rusty-bends-overhaul): the next request starts at row 0, wherever this one failed.
    pub(super) fn failed(&mut self) {
        self.reading = None;
        self.kept.failed();
    }

    /// The request is cancelled, in its prompt or its reply.
    pub(super) fn cancelled(&mut self) {
        self.kept.cancelled();
    }

    /// Whether an earlier request was.
    pub(super) fn doubt(&self) -> bool {
        self.kept.doubt()
    }

    /// The lane is cleared, as it is before every request: a prompt that was not read to its end goes, and
    /// one that was stays.
    pub(super) fn dropped(&mut self) {
        if self.reading.is_some() {
            self.failed();
        }
    }

    /// Before a step that writes from row `row` on: see [`Snapshots::before_step`].
    pub(super) fn before_step(&mut self, session: &mut DagSession, row: u64, guard: Guard) -> Result<()> {
        self.kept.before_step(session, row, guard).map_err(|e| format!("{WHAT}: copy a prompt to host memory: {e}"))
    }

    /// While no request waits: see [`Snapshots::idle`].
    #[allow(dead_code)]
    pub(super) fn idle(&mut self, session: &mut DagSession, stop: &mut dyn FnMut() -> bool, guard: Guard) -> Result<()> {
        self.idle_saving(session, true, stop, guard)
    }

    /// While no request waits: copies kept prompts to host memory or disk only when `may_save` is true.
    pub(super) fn idle_saving(&mut self, session: &mut DagSession, may_save: bool, stop: &mut dyn FnMut() -> bool, guard: Guard) -> Result<()> {
        self.kept.idle(session, may_save, stop, guard).map_err(|e| format!("{WHAT}: copy a prompt to host memory or disk: {e}"))
    }

    pub(super) fn stats(&self) -> Option<PrefixStats> {
        self.kept.stats()
    }

    pub(super) fn park_last(&self) -> Option<ParkReport> {
        self.kept.park_last()
    }
}

#[cfg(test)]
mod tests {
    use super::super::plan::{self, MAX_TILE, MIN_TILE};
    use super::*;
    use crate::engine::inkling2::{packer::IkExpertFmt, tests::mini, IK_CHUNK};

    fn load(max_ctx: u64, tile: u64) -> (IkDims, Plan, State) {
        let fmts = (0..24).map(|l| if l % 6 == 5 { IkExpertFmt::W8 } else { IkExpertFmt::W4 }).collect();
        let d = IkDims::from_spec(&mini(), MAX_TILE).unwrap().with_routed(true, fmts).with_pieces();
        let p = plan::build(&d, max_ctx, tile).unwrap();
        let s = State::planned(&d, &p).unwrap();
        (d, p, s)
    }

    #[test]
    fn the_state_is_every_cache_ring_and_history_once() {
        for max_ctx in [4 * IK_CHUNK, 256 * IK_CHUNK] {
            let (d, p, s) = load(max_ctx, MAX_TILE);
            assert_eq!(s.each(), p.rings);
            assert_eq!(s.rows.caches.iter().map(|c| c.bytes()).sum::<u64>(), p.kv);
            assert!(s.live.iter().enumerate().all(|(i, a)| s.live[i + 1..].iter().chain(&s.rows.caches).all(|b| !a.overlaps(*b))));
            // a row of a key cache is one of each K/V head, 128 BF16 channels wide, and one of a value
            // cache holds all of them
            let [keys, values] = s.saved().unwrap();
            assert_eq!((keys.heads, keys.row_bytes, keys.block), (d.nkv, 256, 128));
            assert_eq!((values.heads, values.row_bytes, values.block), (1, 256 * d.nkv, 128));
            assert_eq!([keys, values].map(|p| (p.caches.len(), p.layout(s.interval).unwrap())).map(|p| p.0), [s.rows.caches.len() / 2; 2]);
        }
    }

    /// A file holds the same bytes whatever the context of the load that writes it: the same caches,
    /// rings and histories in the same order.
    #[test]
    fn a_file_is_the_same_for_every_context() {
        let of = |ctx| {
            let (d, p, s) = load(ctx, MAX_TILE);
            let names: Vec<String> = p.buffers.keys().filter(|n| class(&d, n) == Class::Ring).cloned().collect();
            let sizes: Vec<u64> = s.named.iter().map(|s| s.bytes()).collect();
            assert_eq!(sizes.len(), names.len());
            assert_eq!(s.interval % s.group, 0);
            (names, sizes, s.contents().unwrap().layout())
        };
        assert_eq!(of(4 * IK_CHUNK), of(256 * IK_CHUNK));
    }

    /// A prompt that is read ahead gives way behind 512 rows at most, in the tiles of a load that reads 1,024
    /// at once too, and its tiles end at the positions it keeps. Every other prompt is read as ever.
    #[test]
    fn a_prompt_read_ahead_stops_every_512_rows() {
        for (max_ctx, tile) in [(4 * IK_CHUNK, MAX_TILE), (4 * IK_CHUNK, MIN_TILE), (256 * IK_CHUNK, MAX_TILE)] {
            let (d, p, s) = load(max_ctx, tile);
            let bucket = |end: u64| crate::engine::inkling2::step_bucket(end.div_ceil(d.chunk), plan::chunks(&d, max_ctx));
            for len in [300u64, 1_024, 1_025, 5_000, 7_777] {
                for reuse in [Reuse::Ahead, Reuse::Keep, Reuse::Asked] {
                    let prompt: Vec<i32> = (0..len as i32).collect();
                    let plan = PrefixCache::new(s.interval, 3, 0, true, max_ctx).plan(&prompt, &[], reuse, false);
                    let (mut pos, mut ends, mut widest_read) = (0, Vec::new(), 0);
                    while pos < len {
                        let widest = plan::tile_rows(&d, p.tile, max_ctx, pos, &bucket);
                        let end = tile_end(&plan, s.interval, pos, len);
                        let rows = plan::tile_at(end - pos, widest, max_ctx - pos).0;
                        (pos, widest_read) = (pos + rows, widest_read.max(rows));
                        ends.push(pos);
                    }
                    assert!(plan.captures.iter().all(|c| ends.contains(&(c.0 * s.interval))), "{ends:?} without {:?}", plan.captures);
                    let most = if reuse == Reuse::Ahead { p.tile.min(512) } else { p.tile };
                    assert_eq!(widest_read, most.min(len), "{reuse:?}, {len} rows in tiles of {}", p.tile);
                }
            }
        }
    }

    /// Every kept position is the end of a tile of a cold read of any prompt that goes past it, and
    /// from there both read the same tiles.
    #[test]
    fn a_resumed_prompt_reads_the_tiles_of_a_cold_one() {
        for (max_ctx, tile) in [(4 * IK_CHUNK, MAX_TILE), (4 * IK_CHUNK, MIN_TILE), (256 * IK_CHUNK, MAX_TILE)] {
            let (d, p, s) = load(max_ctx, tile);
            assert!(s.interval >= tile && s.interval % block(&d) == 0 && d.chunk % s.interval == 0);
            let bucket = |end: u64| crate::engine::inkling2::step_bucket(end.div_ceil(d.chunk), plan::chunks(&d, max_ctx));
            let ends = |mut pos: u64, len: u64| {
                let mut out = vec![pos];
                while pos < len {
                    let widest = plan::tile_rows(&d, p.tile, max_ctx, pos, &bucket);
                    pos += plan::tile_at(len - pos, widest, max_ctx - pos).0;
                    out.push(pos);
                }
                out
            };
            for len in [s.interval + 1, 3 * s.interval - 1, max_ctx / 2 + 77, max_ctx - 1] {
                let cold = ends(0, len);
                for at in [s.interval, (len - 1) / s.interval * s.interval] {
                    let i = cold.iter().position(|&e| e == at).expect("a cold read ends a tile there");
                    assert_eq!(cold[i..], ends(at, len));
                }
            }
        }
    }

    #[test]
    fn a_load_keeps_what_fits_behind_its_context() {
        let (_, p, s) = load(16 * IK_CHUNK, MAX_TILE);
        let base = p.total().unwrap();
        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        cfg.prefix_slots = 4;
        for (room, want) in [(4 * s.each(), 4), (4 * s.each() - 1, 3), (0, 0)] {
            assert_eq!(s.plan_kept(&cfg, base, Some(base + room)).unwrap().slots, want);
        }
        assert!(s.plan_kept(&cfg, base, Some(base - 1)).unwrap_err().contains(&base.to_string()));
        // parked prompts are whole chunks of the caches with a copy of the rest
        cfg.park = Some(crate::prefix_park::Config { bytes: 8 << 30, rows: 5000, copy: Default::default() });
        let park = s.plan_kept(&cfg, base, None).unwrap().park.unwrap();
        assert_eq!((park.slot_rows() % s.rows.chunk_rows, park.state_bytes), (0, s.each()));
    }

    /// A request that fails behind its prompt, as one with scores that are not finite does, leaves nothing
    /// to go on from. Clearing the lane between two requests keeps a prompt that was read.
    #[test]
    fn a_request_that_fails_behind_its_prompt_keeps_none_of_it() {
        let prompt: Vec<i32> = (0..1000).collect();
        let half = || {
            let mut kept = Snapshots::of_table(PrefixCache::new(256, 2, 64, true, 0));
            assert_eq!(kept.table().plan(&prompt, &[], true, false).resume, 0);
            Prompts { kept, interval: 256, reading: Some((prompt.clone(), vec![], Reused::default())) }
        };
        // the row a later request with this prompt starts at, behind what `ends` the first one
        let starts = |whole: bool, ends: fn(&mut Prompts)| {
            let mut p = half();
            if whole {
                p.whole(1000);
            }
            ends(&mut p);
            assert!(p.reading.is_none());
            p.kept.table().peek(&prompt, &[], true, false).resume
        };
        assert_eq!(starts(true, Prompts::dropped), 768);
        assert_eq!(starts(true, Prompts::failed), 0);
        assert_eq!([starts(false, Prompts::dropped), starts(false, Prompts::failed)], [0; 2]);
        // Distinct steering dose marks isolate kept prompts from unsteered ones and each other.
        let mut kept = Snapshots::of_table(PrefixCache::new(256, 2, 64, true, 0));
        let mark_a = ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: [1, 2] };
        let mark_b = ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: [3, 4] };
        assert_eq!(kept.table().plan(&prompt, &[mark_a], true, false).resume, 0);
        let mut p = Prompts { kept, interval: 256, reading: Some((prompt.clone(), vec![mark_a], Reused::default())) };
        p.whole(1000);
        assert_eq!(p.kept.table().peek(&prompt, &[mark_a], true, false).resume, 768);
        assert_eq!(p.kept.table().peek(&prompt, &[], true, false).resume, 0);
        assert_eq!(p.kept.table().peek(&prompt, &[mark_b], true, false).resume, 0);
    }

    /// The copies of a kept position take few enough commands to prepare for several positions.
    #[test]
    fn a_kept_position_takes_few_copies() {
        for max_ctx in [4 * IK_CHUNK, 256 * IK_CHUNK] {
            let (_, p, s) = load(max_ctx, MAX_TILE);
            let mut arena = Arena::hbm(0x1001_6000_8000_0000, 256 << 30).unwrap();
            let all = arena.persistent(p.total().unwrap(), 4096).unwrap();
            let place = arena.persistent(s.each(), 4096).unwrap();
            let t = direct_prefix::transfers(&direct_prefix::moves(&s.live, place).unwrap(), [all, place]).unwrap();
            assert_eq!(t.iter().map(|t| t.rows * t.width).sum::<u64>(), s.each());
            eprintln!("{} spans of {:.1} MiB in {} copies, {} programs", s.live.len(), s.each() as f64 / 1048576.0, t.len(), direct_prefix::program_starts(&t).len());
            assert!(t.len() <= s.live.len());
        }
    }
}
