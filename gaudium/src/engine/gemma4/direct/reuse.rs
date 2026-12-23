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
use super::plan::{Layout, CHUNK, TILE};
use super::runtime::Resident;
use crate::core::hbm::grant_prefix_slots;
use crate::engine::direct_prefix::{park_from, slot_bytes, Linear, Rows, Snapshots, MAX_SLOTS};
use crate::engine::qwen3::{park_tier::ParkPlan, prefix_cache::PrefixCache};
use crate::engine::EngineConfig;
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
}

impl Kept {
    pub(crate) fn park_bytes(&self) -> u64 {
        self.park.as_ref().map_or(0, ParkPlan::bytes)
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.slots_bytes + self.park_bytes()
    }
}

/// The K/V of the layers of one kind that own theirs.
fn caches(l: &Layout, global: bool) -> Vec<Span> {
    l.kv.iter().enumerate().filter(|&(i, _)| l.d.is_global(i) == global).filter_map(|(_, kv)| *kv).flat_map(|kv| [kv.k, kv.v]).collect()
}

/// The state later rows overwrite: every sliding ring.
// TODO(rusty-bends-overhaul): the rings and the append-only rows are every cache of the layout,
// each in exactly one of the two.
fn rings(l: &Layout) -> Vec<Span> {
    caches(l, false)
}

/// The global caches, which a prompt pass only appends to.
fn rows(l: &Layout) -> Rows {
    Rows { caches: caches(l, true), chunks: u64::from(l.chunks()), chunk_rows: u64::from(CHUNK), compact: None }
}

/// What a load of `cfg` keeps, beside `base` bytes of the rest of its plan on a card of `card`
/// bytes (`None`: what is asked). The context comes first: a load keeps as many of the positions
/// asked for as fit behind it. Parking that was asked for and does not fit refuses the load.
// TODO(rusty-bends-overhaul): `base` plus the kept bytes fits the card whenever `base` does, and
// a worker told its parent's counts plans the same bytes.
pub(super) fn plan_kept(cfg: &EngineConfig, l: &Layout, base: u64, card: Option<u64>) -> Result<Kept, String> {
    let each = slot_bytes(&rings(l));
    let asked = cfg.prefix_slots.min(MAX_SLOTS);
    let slots = card.map_or(asked, |card| grant_prefix_slots(asked, each, base, card));
    let slots_bytes = slots * each;
    if slots < asked {
        eprintln!("[g4-direct] prompt reuse keeps {slots} of {asked} positions: {each} B each beside a plan of {base} B");
    }
    let ask = cfg.park.as_ref();
    let park = if slots > 0 {
        park_from(cfg.park_told, ask, &rows(l), INTERVAL, each, slots, base + slots_bytes, card).map_err(|e| format!("Gemma 4 Direct prefix park: {e}"))?
    } else {
        if ask.is_some() {
            eprintln!("[g4-direct] prefix park: off (it parks the positions prompt reuse keeps, and this load keeps none)");
        }
        None
    };
    Ok(Kept { slots, slots_bytes, park })
}

/// The table of kept positions and the copies behind it, prepared at load.
pub(super) fn snapshots(r: &mut Resident, kept: &Kept, guard: &dyn Fn() -> Result<(), String>) -> super::runtime::Result<Snapshots> {
    let (rings, rows) = (rings(&r.layout), rows(&r.layout));
    let live = Linear(&rings);
    let table = PrefixCache::new(INTERVAL, kept.slots, slot_bytes(&rings), true, 0);
    let s = Snapshots::prepare(&mut r.session, table, &live, guard)?;
    match kept.park {
        Some(plan) => s.with_parking(&mut r.session, rows, &live, plan, guard),
        None => Ok(s),
    }
}

#[cfg(test)]
mod tests {
    use super::super::plan::dims;
    use super::*;
    use crate::engine::gemma4::tests::{b12, b31};

    const GIB: u64 = 1 << 30;

    fn cfg(slots: u64) -> EngineConfig {
        let mut c = EngineConfig::new("model".into(), "kernels".into());
        c.prefix_slots = slots;
        c
    }

    #[test]
    fn the_rings_and_the_rows_are_every_cache_once() {
        for spec in [b12(), b31()] {
            let l = Layout::plan(&dims(&spec).unwrap(), 12_288).unwrap();
            let (a, b) = (rings(&l), rows(&l));
            let bytes = |v: &[Span]| v.iter().map(|s| s.bytes()).sum::<u64>();
            assert_eq!((bytes(&a), bytes(&b.caches)), (l.bytes.kv_ring, l.bytes.kv_global));
            assert!(a.iter().all(|x| b.caches.iter().all(|y| !x.overlaps(*y))));
            assert_eq!(b.chunk_bytes().unwrap().0 * 3 * b.caches.len() as u64, l.bytes.kv_global);
        }
    }

    #[test]
    fn a_load_keeps_what_fits_behind_its_context() {
        let l = Layout::plan(&dims(&b12()).unwrap(), 4096).unwrap();
        let each = l.bytes.kv_ring;
        let base = 30 * GIB;
        let slots = |asked, card| plan_kept(&cfg(asked), &l, base, card).unwrap().slots;
        assert_eq!(slots(8, None), 8);
        assert_eq!(slots(99, None), MAX_SLOTS);
        assert_eq!(slots(8, Some(base + 8 * each)), 8);
        assert_eq!(slots(8, Some(base + 8 * each - 1)), 7);
        assert_eq!(slots(8, Some(base)), 0);
        assert_eq!(plan_kept(&cfg(0), &l, base, None).unwrap().bytes(), 0);
    }

    #[test]
    fn a_worker_plans_the_parking_its_parent_did() {
        let l = Layout::plan(&dims(&b12()).unwrap(), 12_288).unwrap();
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
        // asked and no room for one slot: refused
        assert!(plan_kept(&c, &l, 30 * GIB, Some(30 * GIB + parent.slots_bytes)).is_err());
    }
}
