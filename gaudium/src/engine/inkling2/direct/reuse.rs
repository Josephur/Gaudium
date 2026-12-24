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
use super::plan::{Plan, MIN_TILE};
use crate::engine::direct_files::{self, Contents, Disk};
use crate::engine::direct_host::SavedRows;
use crate::engine::direct_prefix::{self, Compact, Kept, Rows, Snapshots};
use crate::engine::inkling2::{is_hist_name, is_kv_name, IkDims};
use crate::engine::qwen3::park_tier::ParkReport;
use crate::engine::qwen3::prefix_cache::{Plan as Reused, PrefixCache, PrefixStats};
use crate::engine::EngineConfig;
use crate::prompt_store::{Key, Store, FLAG_DIR};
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
    heads: u64,
    block: u64,
    interval: u64,
    fp8_experts: bool,
}

impl State {
    /// The state of the load `plan` describes, whose buffers lie at `at`.
    // TODO(rusty-bends-overhaul): the live spans and the append-only caches are every K/V and
    // history buffer of the plan, each in exactly one of the two.
    pub(super) fn of(d: &IkDims, plan: &Plan, at: &BTreeMap<String, Span>) -> Result<Self> {
        let (mut live, mut caches) = (vec![], vec![]);
        for name in plan.buffers.keys().filter(|n| is_kv_name(n) || is_hist_name(n)) {
            let span = *at.get(name).ok_or_else(|| format!("{WHAT}: {name} has no place"))?;
            if is_kv_name(name) && !name.ends_with("ring") { &mut caches } else { &mut live }.push(span);
        }
        let named = live.clone();
        live.sort_by_key(|s| s.address());
        let rows = Rows { caches, chunks: super::plan::chunks(d, plan.max_ctx), chunk_rows: d.chunk, compact: None };
        Ok(Self { live, named, group: interval(d, MIN_TILE), rows, heads: d.nkv, block: block(d), interval: interval(d, plan.tile), fp8_experts: d.fp8_banks })
    }

    /// The state before the card is opened: the sizes are the load's, the addresses are not.
    pub(super) fn planned(d: &IkDims, plan: &Plan) -> Result<Self> {
        const BASE: u64 = 0x1001_6000_8000_0000;
        let mut arena = Arena::hbm(BASE, 256 << 30).map_err(|e| e.to_string())?;
        let at = plan.buffers.iter().map(|(name, &bytes)| {
            Ok((name.clone(), arena.persistent(super::bind::up(bytes)?, super::bind::ALIGN).map_err(|e| e.to_string())?))
        });
        Self::of(d, plan, &at.collect::<Result<_>>()?)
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

    /// The append-only rows as host memory holds them.
    fn saved(&self) -> Result<SavedRows> {
        let (chunk, _) = self.rows.chunk_bytes().map_err(|e| e.to_string())?;
        let rows = self.heads * self.rows.chunk_rows;
        Ok(SavedRows { caches: self.rows.caches.clone(), chunk_rows: self.rows.chunk_rows, heads: self.heads, row_bytes: chunk / rows, block: self.block })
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
            s.with_host(session, &[self.saved()?], &[hbm], guard)
        };
        made().map_err(|e| format!("{WHAT} prompt reuse: {e}"))
    }

    /// What a file holds of a prompt: its rows in the global caches, and the rings and histories behind
    /// them.
    // TODO(rusty-bends-overhaul): loads of one checkpoint and tile write the same bytes for a prompt,
    // whatever their contexts.
    fn contents(&self) -> Result<Contents> {
        Ok(Contents { rows: vec![self.saved()?], group: self.group, state: self.named.clone(), drafter: Vec::new() })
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
            let mut key = direct_files::identity("Inkling 2 Direct 1", &cfg.kernels_dir, &["GAUDIUM_DIRECT_", "GAUDIUM_IK_"], &cfg.model_dir)?;
            key.extend([
                ("prompt tiles", format!("{} rows, positions {} apart", plan.tile, self.interval)),
                ("weights", if self.fp8_experts { "BF16, FP8 experts" } else { "as the checkpoint stores them" }.into()),
                ("K/V", if self.block == 256 { "FP8" } else { "BF16" }.into()),
                ("layout", of.layout()),
            ]);
            Disk::new(vec![Store::new(store, Key(key))], vec![hbm], of)
        };
        made().map(Some).map_err(|e| format!("{WHAT} saved prompts: {e}"))
    }
}

/// Prompt reuse of one load as its server calls it: [`Self::admit`] before the first prompt tile,
/// [`Self::read`] after every one, and [`Self::stopped`] or [`Self::failed`] when the request ends
/// before its last. One request at a time.
pub(super) struct Prompts {
    kept: Snapshots,
    disk: Option<Disk>,
    interval: u64,
    /// The request whose prompt is being read.
    reading: Option<(Vec<i32>, Reused)>,
}

impl Prompts {
    /// The kept positions, parking, host memory and disk store of a load, prepared at load.
    pub(super) fn open(s: &State, session: &mut DagSession, hbm: ResidentBuffer, cfg: &EngineConfig, plan: &Plan, kept: &Kept, guard: Guard) -> Result<Self> {
        Ok(Self { kept: s.snapshots(session, hbm, kept, guard)?, disk: s.disk(hbm, cfg, plan, kept)?, interval: s.interval, reading: None })
    }

    /// A request with this prompt starts: its state is on the card up to row `resume` of the
    /// result, where its first tile starts. `wanted`: it may start from an earlier prompt.
    pub(super) fn admit(&mut self, session: &mut DagSession, prompt: &[i32], wanted: bool, guard: Guard) -> Result<Reused> {
        // (a request that ended without a word may have left half a state)
        if self.reading.is_some() {
            self.failed();
        }
        let begun = self.kept.begin_with(session, self.disk.as_mut(), prompt, &[], wanted, true, guard).and_then(|plan| {
            // (the state it starts from may be the one to save)
            if let Some(disk) = self.disk.as_mut().filter(|_| plan.resume > 0) {
                disk.save(session, plan.resume, true, guard)?;
            }
            Ok(plan)
        });
        let plan = begun.map_err(|e| {
            self.kept.failed();
            format!("{WHAT}: start from a kept prompt: {e}")
        })?;
        self.reading = Some((prompt.to_vec(), plan.clone()));
        Ok(plan)
    }

    /// The tile of the rows `from .. to` is drained: keeps the state behind it where that is due.
    /// Behind the prompt's last row the request is done here: generation only writes further on.
    pub(super) fn read(&mut self, session: &mut DagSession, from: u64, to: u64, guard: Guard) -> Result<()> {
        let Some((prompt, plan)) = &self.reading else { return Err(format!("{WHAT}: a prompt tile without a request")) };
        let done = to == prompt.len() as u64;
        let kept = self.kept.drained(session, plan, from, to, true, guard).and_then(|_| {
            self.disk.as_mut().map_or(Ok(()), |d| d.save(session, to, true, guard))
        });
        if let Err(e) = kept {
            self.failed();
            return Err(format!("{WHAT}: keep the prompt up to row {to}: {e}"));
        }
        if let Some((prompt, _)) = self.reading.take_if(|_| done) {
            self.kept.finished(&prompt, &[], to);
        }
        Ok(())
    }

    /// The request was cancelled, its tiles drained up to row `rows`: keeps them for the request
    /// that asks again. After its prompt's last row there is nothing left to do.
    // TODO(rusty-bends-overhaul): the state is kept only at a position a cold read is resumed at.
    pub(super) fn stopped(&mut self, session: &mut DagSession, rows: u64, guard: Guard) -> Result<()> {
        let Some((prompt, _)) = self.reading.take() else { return Ok(()) };
        let whole = rows.is_multiple_of(self.interval);
        self.kept.stopped(session, &prompt, &[], rows, whole, guard).map(|_| ()).map_err(|e| {
            self.kept.failed();
            format!("{WHAT}: keep a cancelled prompt: {e}")
        })
    }

    /// The request failed while its prompt was read: nothing of it is kept.
    pub(super) fn failed(&mut self) {
        if self.reading.take().is_some() {
            self.kept.failed();
        }
    }

    /// While no request waits: see [`Snapshots::idle`].
    pub(super) fn idle(&mut self, session: &mut DagSession, stop: &mut dyn FnMut() -> bool, guard: Guard) -> Result<()> {
        self.kept.idle(session, true, stop, guard).map_err(|e| format!("{WHAT}: copy a prompt to host memory: {e}"))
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
        let mut d = IkDims::from_spec(&mini(), MAX_TILE).unwrap().with_routed(true, fmts).with_pieces();
        d.chunk = plan::chunk_rows(&d, max_ctx);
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
            // a row of a cache is one of each K/V head, 128 BF16 channels wide
            let rows = s.saved().unwrap();
            assert_eq!((rows.heads, rows.row_bytes, rows.block), (d.nkv, 256, 128));
            rows.layout(s.interval).unwrap();
        }
    }

    /// A file holds the same bytes whatever the context of the load that writes it: the same caches,
    /// rings and histories in the same order.
    #[test]
    fn a_file_is_the_same_for_every_context() {
        let of = |ctx| {
            let (_, p, s) = load(ctx, MAX_TILE);
            let names: Vec<String> = p.buffers.keys().filter(|n| is_hist_name(n) || is_kv_name(n) && n.ends_with("ring")).cloned().collect();
            let sizes: Vec<u64> = s.named.iter().map(|s| s.bytes()).collect();
            assert_eq!(sizes.len(), names.len());
            assert_eq!(s.interval % s.group, 0);
            (names, sizes, s.contents().unwrap().layout())
        };
        assert_eq!(of(4 * IK_CHUNK), of(256 * IK_CHUNK));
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
