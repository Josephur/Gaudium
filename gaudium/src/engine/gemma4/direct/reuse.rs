//! Prompt reuse of Gemma 4 Direct on the shared Direct prefix code (`engine/direct_prefix.rs`):
//! this file describes the family's state and sizes the positions a load keeps.
//!
//! - The global layers' K/V rows are only appended: they stay where the prefill wrote them.
//! - The sliding layers' rings are overwritten by later rows: a kept position holds a copy of all
//!   of them.
//! - Positions are two prompt tiles apart, so a resumed prompt runs the same tile pairs over the
//!   same rows as a cold one, and its picks are the same bits.
//! - A prompt another conversation pushes off the card goes to a parking slot
//!   (`--prefix-park-gb`), by whole chunks of the global caches.
//! - With `--prompt-store` a file holds the rings behind a kept position and the chunks of the
//!   global caches below it ([`disk`]).
use super::plan::{Decoder, LaneBytes, LaneLayout, Layout, CHUNK, TILE};
use super::runtime::Resident;
use crate::core::hbm::check_hbm_fit;
use crate::engine::direct_host::{LaneRows, SavedRows};
use crate::engine::direct_files::{self, Contents, Disk};
use crate::engine::direct_lanes::LaneKeep;
use crate::engine::direct_prefix::{fit_kept, park_from, Linear, Rows, Snapshots, MAX_SLOTS};
use crate::engine::qwen3::{park_tier::ParkPlan, prefix_cache::PrefixCache};
use crate::engine::EngineConfig;
use crate::prompt_store::{Config, Key, Store, FLAG_DIR};

use g2cf_exec::arena::Span;

/// Rows between two positions a request can resume at.
pub(super) const INTERVAL: u64 = 2 * TILE as u64;

/// What a load keeps of earlier prompts.
#[derive(Clone, Debug, Default)]
pub(crate) struct Kept {
    /// Prompt positions kept on the card, and the bytes of all of them.
    pub(crate) slots: u64,
    pub(crate) slots_bytes: u64,
    /// Whole prompts parked beside the held one.
    pub(crate) park: Option<ParkPlan>,
    /// The lanes of a load that serves several, what they keep and their bytes; `slots` are then each
    /// lane's.
    pub(crate) lanes: Option<(u32, LaneKeep, LaneBytes)>,
}

impl Kept {
    pub(crate) fn park_bytes(&self) -> u64 {
        self.park.as_ref().map_or(0, ParkPlan::bytes)
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.slots_bytes + self.park_bytes() + self.lanes.map_or(0, |l| l.2.total())
    }

    /// The parked prompts of the load and their rows, as its worker is told them.
    pub(crate) fn parked(&self) -> (u64, u64) {
        let lanes = self.lanes.map_or((0, 0), |l| (l.1.shelves, l.1.rows));
        self.park.map_or(lanes, |p| (p.slots, p.slot_rows()))
    }
}

/// The global caches, which a prompt pass only appends to.
// TODO(rusty-bends-overhaul): the rings and the append-only rows are every cache of the layout,
// each in exactly one of the two.
pub(super) fn rows(l: &Decoder) -> Rows {
    let caches = l.kv.iter().enumerate().filter(|&(i, _)| l.d.is_global(i)).filter_map(|(_, kv)| *kv).flat_map(|kv| [kv.k, kv.v]).collect();
    Rows { caches, chunks: u64::from(l.chunks()), chunk_rows: u64::from(CHUNK), compact: None }
}

/// `rows` as the prompts saved in host memory see them. The bytes of a row follow the cache's format,
/// and 256 rows are whole blocks of either format's row order.
// TODO(rusty-bends-overhaul): a chunk is its heads' rows and nothing else, in either format.
fn host_rows(l: &Decoder, rows: &Rows) -> Result<SavedRows, Box<dyn std::error::Error>> {
    let (heads, chunk) = (l.d.heads(true).0, rows.chunk_bytes()?.0);
    Ok(SavedRows { caches: rows.caches.clone(), chunk_rows: u64::from(CHUNK), heads, row_bytes: chunk / (heads * u64::from(CHUNK)), block: 256 })
}

/// What a load of `cfg` keeps, beside `base` bytes of the rest of its plan on a card of `card`
/// bytes (`None`: what is asked). Kept positions and parking give way to the context, asked for or
/// not (`direct_prefix::fit_kept`, `park_from`); a load is refused only when the rest of its plan
/// does not fit.
// TODO(rusty-bends-overhaul): `base` plus the kept bytes fits the card whenever `base` does, and
// a worker told its parent's counts plans the same bytes.
pub(super) fn plan_kept(cfg: &EngineConfig, l: &Layout, base: u64, card: Option<u64>) -> Result<Kept, String> {
    let each = l.rings.bytes();
    // (a prompt on disk is a kept position, so the load keeps one where it has room for it)
    let asked = cfg.prefix_slots.max(cfg.prompt_store.is_some().into()).min(MAX_SLOTS);
    let usable = || card;
    let slots = fit_kept("Gemma 4 Direct", asked, usable, |n| Ok(base + n * each))?;
    let slots_bytes = slots * each;
    if let Some(card) = card {
        check_hbm_fit(base, card).map_err(|_| format!("Gemma 4 Direct needs {base} bytes of HBM without kept prompt positions, {card} usable"))?;
    }
    let ask = cfg.park.as_ref();
    let park = if slots > 0 {
        park_from("Gemma 4 Direct", cfg.park_told, ask, &rows(l), INTERVAL, each, slots, base + slots_bytes, card).map_err(|e| format!("Gemma 4 Direct prefix park: {e}"))?
    } else {
        if ask.is_some() {
            eprintln!("[g4-direct] prefix park: off (it parks the positions prompt reuse keeps, and this load keeps none)");
        }
        None
    };
    Ok(Kept { slots, slots_bytes, park, lanes: None })
}

/// The table of kept positions and the copies behind it, prepared at load.
pub(super) fn snapshots(r: &mut Resident, kept: &Kept, guard: &dyn Fn() -> Result<(), String>) -> super::runtime::Result<Snapshots> {
    let (rings, rows) = (r.layout.rings, rows(&r.layout));
    let live = Linear(&[rings]);
    let table = PrefixCache::new(INTERVAL, kept.slots, rings.bytes(), true, 0);
    let host = host_rows(&r.layout, &rows)?;
    let mut s = Snapshots::prepare(&mut r.session, table, &live, guard)?;
    if let Some(plan) = kept.park {
        s = s.with_parking(&mut r.session, rows, &live, plan, guard)?;
    }
    s.with_host(&mut r.session, &[host], &[r.hbm], guard)
}

/// Where lane `lane` of `lanes` keeps its prompts, of `slots` positions each.
// TODO(rusty-bends-overhaul): the rows and the places are the lane's own, and no step of another lane
// writes them.
pub(super) fn lane_rows(lanes: &LaneLayout, lane: usize, slots: usize) -> super::runtime::Result<LaneRows> {
    let l = &lanes.seats.get(lane).ok_or("a lane outside the load")?.dec;
    let kept = lanes.kept.get(lane * slots..(lane + 1) * slots).ok_or("a lane without its kept positions")?;
    Ok(LaneRows { rows: vec![host_rows(l, &rows(l))?], first: vec![], slots: kept.iter().map(|&s| vec![s]).collect() })
}

/// What a file holds of a prompt: its rows in the global caches and the rings behind them.
pub(super) fn contents(rows: SavedRows, rings: Span) -> Contents {
    Contents { rows: vec![rows], group: TILE.into(), state: vec![rings], drafter: Vec::new() }
}

/// Prompts of this load on disk, keyed by all that decides the bytes behind a prompt tile but the
/// tokens. (A drafter reads the target's caches and leaves nothing in them: loads with and without
/// one share their files.) `None`: `cfg` asks for none, or the load keeps no position to save.
// TODO(rusty-bends-overhaul): two loads of one build with equal keys write the same bytes for the
// same prompt.
pub(super) fn disk(r: &Resident, cfg: &EngineConfig, fp8: bool, kept: &Kept) -> super::runtime::Result<Option<Disk>> {
    let Some(store) = &cfg.prompt_store else { return Ok(None) };
    if kept.slots == 0 {
        eprintln!("[gaudium] saved prompts: off ({FLAG_DIR} needs a kept prompt position, and this load keeps none)");
        return Ok(None);
    }
    let of = contents(host_rows(&r.layout, &rows(&r.layout))?, r.layout.rings);
    Disk::new(vec![store_of(store, &of, cfg, fp8)?], vec![r.hbm], of).map(Some)
}

/// The files of a load with one lane or several, which write the same bytes for a prompt.
pub(super) fn store_of(store: &Config, of: &Contents, cfg: &EngineConfig, fp8: bool) -> super::runtime::Result<Store> {
    let mut key = direct_files::identity("Gemma 4 Direct 2", &cfg.kernels_dir, &["GAUDIUM_DIRECT_"], &cfg.model_dir)?;
    key.extend([
        ("prompt tiles", format!("pairs of {TILE} rows")),
        ("weights", direct_files::weights(cfg, fp8)),
        ("K/V", format!("{:?}", cfg.kv_dtype)),
        ("layout", of.layout()),
    ]);
    Ok(Store::new(store, Key(key)))
}

#[cfg(test)]
mod tests {
    use super::super::plan::Extra;
    use super::super::plan::dims;
    use super::*;
    use crate::engine::gemma4::tests::{b12, b31, e2b, e4b};

    const GIB: u64 = 1 << 30;

    fn cfg(slots: u64) -> EngineConfig {
        let mut c = EngineConfig::new("model".into(), "kernels".into());
        c.prefix_slots = slots;
        c
    }

    #[test]
    fn the_rings_and_the_rows_are_every_cache_once() {
        for spec in [b12(), b31()] {
            let l = Layout::plan(&dims(&spec).unwrap(), 12_288, &Extra::default()).unwrap();
            let b = rows(&l);
            assert_eq!(l.rings.bytes(), l.bytes.kv_ring);
            assert_eq!(b.caches.iter().map(|s| s.bytes()).sum::<u64>(), l.bytes.kv_global);
            assert!(b.caches.iter().all(|y| !l.rings.overlaps(*y)));
            // the rings of the sliding layers tile the one allocation the copies move
            let mut at = l.rings.address();
            for (_, kv) in l.kv.iter().enumerate().filter(|&(i, _)| !l.d.is_global(i)) {
                for s in kv.map(|kv| [kv.k, kv.v]).unwrap() {
                    assert_eq!(s.address(), at);
                    at += s.bytes();
                }
            }
            assert_eq!(at, l.rings.address() + l.rings.bytes());
            assert_eq!(b.chunk_bytes().unwrap().0 * 3 * b.caches.len() as u64, l.bytes.kv_global);
        }
    }

    #[test]
    fn rows_saved_in_host_memory_are_those_of_the_format() {
        for spec in [e2b(), e4b(), b12(), b31()] {
            for (kv8, el) in [(false, 2), (true, 1)] {
                let d = crate::engine::gemma4::G4Dims { kv8, ..dims(&spec).unwrap() };
                let l = Layout::plan(&d, 12_288, &Extra::default()).unwrap();
                let (nkv, dh) = d.heads(true);
                let h = host_rows(&l, &rows(&l)).unwrap();
                assert_eq!((h.heads, h.row_bytes, h.chunk_rows, h.block), (nkv, dh * el, 4096, 256));
                assert!(h.caches.iter().all(|c| c.bytes() == 3 * 4096 * nkv * dh * el));
                h.layout(u64::from(super::super::plan::TILE)).unwrap();
            }
        }
    }

    /// Every lane's rows and positions are saved from its own caches, and a file of a lane has the layout
    /// of one of the one-lane load.
    #[test]
    fn a_lane_saves_its_own_caches_in_the_layout_of_one_lane() {
        for spec in [b12(), e4b()] {
            let d = dims(&spec).unwrap();
            let one = Layout::plan(&d, 12_288, &Extra::default()).unwrap();
            let lanes = LaneLayout::plan(&one, 3, LaneKeep { slots: 2, shelves: 1, rows: 8192 }).unwrap();
            let alone = contents(host_rows(&one, &rows(&one)).unwrap(), one.rings);
            let mut seen = std::collections::BTreeSet::new();
            for lane in 0..3 {
                let own = lane_rows(&lanes, lane, 2).unwrap();
                own.layout(INTERVAL).unwrap();
                assert_eq!((own.slots.len(), own.first.len()), (2, 0));
                assert!(own.slots.iter().flatten().all(|s| s.bytes() == one.rings.bytes()));
                assert!(own.slots.iter().flatten().chain(&own.rows[0].caches).all(|s| seen.insert(s.address())), "lane {lane}");
                let of = contents(own.rows.into_iter().next().unwrap(), own.slots[0][0]);
                assert_eq!(of.layout(), alone.layout());
            }
            assert!(lane_rows(&lanes, 3, 2).is_err());
        }
    }

    #[test]
    fn a_load_keeps_what_fits_behind_its_context() {
        let l = Layout::plan(&dims(&b12()).unwrap(), 4096, &Extra::default()).unwrap();
        let each = l.bytes.kv_ring;
        let base = 30 * GIB;
        let slots = |asked, card| plan_kept(&cfg(asked), &l, base, card).unwrap().slots;
        assert_eq!(slots(8, None), 8);
        assert_eq!(slots(99, None), MAX_SLOTS);
        assert_eq!(slots(8, Some(base + 8 * each)), 8);
        assert_eq!(slots(8, Some(base + 8 * each - 1)), 7);
        assert_eq!(slots(8, Some(base)), 0);
        assert_eq!(plan_kept(&cfg(0), &l, base, None).unwrap().bytes(), 0);
        // a count asked for on the command line gives way like the default one
        let mut c = cfg(8);
        c.prefix_cache_asked = true;
        for (room, want) in [(8 * each, 8), (8 * each - 1, 7), (0, 0)] {
            assert_eq!(plan_kept(&c, &l, base, Some(base + room)).unwrap().slots, want);
        }
        // prompts on disk need one, and take it where there is room
        let mut c = cfg(0);
        c.prompt_store = crate::prompt_store::from_frame(("/prompts".into(), 0, 1 << 30, false));
        for (room, want) in [(each, 1), (each - 1, 0)] {
            assert_eq!(plan_kept(&c, &l, base, Some(base + room)).unwrap().slots, want);
        }
        // only the rest of the plan refuses a load
        let e = plan_kept(&c, &l, base, Some(base - 1)).unwrap_err();
        assert!(e.contains(&base.to_string()), "{e}");
    }

    #[test]
    fn a_worker_plans_the_parking_its_parent_did() {
        let l = Layout::plan(&dims(&b12()).unwrap(), 12_288, &Extra::default()).unwrap();
        let mut c = cfg(2);
        c.park = Some(crate::prefix_park::Config { bytes: 4 * GIB, rows: 5000, copy: Default::default() });
        let parent = plan_kept(&c, &l, 30 * GIB, Some(90 * GIB)).unwrap();
        let p = parent.park.unwrap();
        // whole chunks of the global caches
        assert_eq!(p.slot_rows(), 8192);
        assert!(p.slots > 0 && p.bytes() <= 4 * GIB);
        let mut child = cfg(parent.slots);
        child.park_told = Some((p.slots, p.slot_rows()));
        assert_eq!(plan_kept(&child, &l, 30 * GIB, Some(90 * GIB)).unwrap().bytes(), parent.bytes());
        // asked and no room for one slot: nothing is parked, and the load goes on
        let k = plan_kept(&c, &l, 30 * GIB, Some(30 * GIB + parent.slots_bytes)).unwrap();
        assert_eq!((k.slots, k.park), (parent.slots, None));
    }
}
