//! Prompt reuse of Gemma 4 Direct on the code every Direct family shares:
//! this file describes the family's state (`engine/direct_state.rs`).
//!
//! - The global layers' K/V rows are only appended: they stay where the prefill wrote them.
//! - The sliding layers' rings are overwritten by later rows: a kept position holds a copy of all
//!   of them.
//! - Positions are two prompt tiles apart, so a resumed prompt runs the same tile pairs over the
//!   same rows as a cold one, and its picks are the same bits.
//! - A prompt another conversation pushes off the card goes to a parking slot
//!   (`--prefix-park-gb`), by whole chunks of the global caches.
//! - With `--prompt-store` a file holds the rings behind a kept position and the chunks of the
//!   global caches below it.
use super::plan::{Decoder, LaneBytes, LaneLayout, Layout, Seat, CHUNK, TILE};
use crate::engine::direct_files;
use crate::engine::direct_host::SavedRows;
use crate::engine::direct_lanes::LaneKeep;
use crate::engine::direct_prefix::{self, Rows};
use crate::engine::direct_state::{FileKey, PromptState};
use crate::engine::qwen3::park_tier::ParkPlan;
use crate::engine::EngineConfig;
use g2cf_exec::arena::Span;

const WHAT: &str = "Gemma 4 Direct";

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

/// What a prompt leaves in the caches of `l`, whose sliding layers' are `rings`, but for the last `drafter`
/// bytes of them: those are the rings of a block drafter, which every pass of the target writes too
/// (`block.rs`). (The size's own drafter reads the target's caches and leaves nothing in them.) The bytes of
/// a row follow the cache's format, and 256 rows are whole blocks of either format's row order.
// TODO(rusty-bends-overhaul): a chunk is its heads' rows and nothing else, in either format; the target's
// rings and the drafter's are the whole of `rings`, each byte in one of them.
fn state(l: &Decoder, rings: Span, drafter: u64) -> Result<PromptState, String> {
    let (heads, rows) = (l.d.heads(true).0, rows(l));
    let chunk = rows.chunk_bytes().map_err(|e| e.to_string())?.0;
    let form = SavedRows { caches: rows.caches, chunk_rows: CHUNK.into(), heads, row_bytes: chunk / (heads * u64::from(CHUNK)), block: 256 };
    let own = rings.bytes().checked_sub(drafter).ok_or("Gemma 4 Direct: a drafter's rings past those of the load")?;
    let part = |at, bytes| rings.subspan(at, bytes).map_err(|e| format!("Gemma 4 Direct rings: {e}"));
    let drafter = if drafter > 0 { vec![part(own, drafter)?] } else { vec![] };
    Ok(PromptState { what: WHAT, rows: vec![form], chunk_rows: CHUNK.into(), state: vec![part(0, own)?], drafter, every: INTERVAL, group: TILE.into(), packed: None })
}

/// The state of the load laid out as `l`: that of its one lane, or of the buffers its lanes' prompts are read on.
pub(super) fn state_of(l: &Layout) -> Result<PromptState, String> {
    state(l, l.rings, l.block.as_ref().map_or(0, |b| b.of.rings()))
}

/// What a load of `cfg` keeps, beside `base` bytes of the rest of its plan on a card of `card`
/// bytes (`None`: what is asked): [`PromptState::plan_kept`].
pub(super) fn plan_kept(cfg: &EngineConfig, l: &Layout, base: u64, card: Option<u64>) -> Result<Kept, String> {
    let direct_prefix::Kept { slots, slots_bytes, park } = state_of(l)?.plan_kept(cfg, base, card)?;
    Ok(Kept { slots, slots_bytes, park, lanes: None })
}

/// The states of the lanes, each with the places of its `slots` kept positions.
// TODO(rusty-bends-overhaul): the rows and the places are the lane's own, and no step of another lane
// writes them.
pub(super) fn lanes(of: &LaneLayout, slots: usize) -> super::runtime::Result<Vec<(PromptState, Vec<Span>)>> {
    let lane = |(i, seat): (usize, &Seat)| {
        let kept = of.kept.get(i * slots..(i + 1) * slots).ok_or("a lane without its kept positions")?;
        Ok((state(&seat.own.dec, seat.rings, 0)?, kept.to_vec()))
    };
    of.seats.iter().enumerate().map(lane).collect()
}

/// The key of the files of a load: all that decides the bytes behind a prompt tile but the tokens.
// TODO(rusty-bends-overhaul): rows made by one block drafter are never read by another, nor by a load whose
// drafter finds none.
pub(super) fn key<'a>(cfg: &'a EngineConfig, fp8: bool, l: &'a Layout) -> FileKey<'a> {
    FileKey {
        engine: "Gemma 4 Direct 2",
        switches: &["GAUDIUM_DIRECT_"],
        kernels: &cfg.kernels_dir,
        target: &cfg.model_dir,
        facts: vec![
            ("prompt tiles", format!("pairs of {TILE} rows")),
            ("weights", direct_files::weights(cfg, fp8)),
            ("K/V", format!("{:?}", cfg.kv_dtype)),
        ],
        drafter: l.block.as_ref().map(|b| (b.of.spec.dir.as_path(), "BF16".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::super::plan::Extra;
    use super::super::plan::dims;
    use crate::engine::direct_prefix::MAX_SLOTS;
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
                let of = state_of(&l).unwrap();
                of.check().unwrap();
                let h = &of.rows[0];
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
            let alone = state_of(&one).unwrap().contents();
            let all = super::lanes(&lanes, 2).unwrap();
            assert_eq!(all.len(), 3);
            let mut seen = std::collections::BTreeSet::new();
            for (lane, (of, slots)) in all.iter().enumerate() {
                let own = of.lane_rows(slots).unwrap();
                own.layout(INTERVAL).unwrap();
                assert_eq!((own.slots.len(), own.first.len()), (2, 0));
                assert!(own.slots.iter().flatten().all(|s| s.bytes() == one.rings.bytes()));
                assert!(own.slots.iter().flatten().chain(&own.rows[0].caches).all(|s| seen.insert(s.address())), "lane {lane}");
                let of = of.contents_of(of.lane_rows(slots).unwrap()).unwrap();
                of.check_lane(&own, INTERVAL, INTERVAL).unwrap();
                assert_eq!(of.layout(), alone.layout());
            }
            assert!(super::lanes(&lanes, 3).is_err());
        }
    }

    /// A block drafter's rows are a part of the saved state of their own and it is in the key, alone or beside
    /// the size's own drafter, whatever either drafts a step. The target's part is the one of a load without it.
    #[test]
    fn a_block_drafter_adds_its_rings_to_a_prompt_and_its_checkpoint_to_the_key() {
        use super::super::{block::BlockDraft, draft::tests::assist, plan::Draft};
        use crate::engine::gemma4::spec::dflash::{tests::{CFG_12B, CFG_31B}, G4DFlash};
        let root = std::env::temp_dir().join(format!("gaudium-g4-block-{}", std::process::id()));
        let dirs = ["one", "two"].map(|n| root.join(n));
        for dir in &dirs {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join("model.safetensors"), dir.to_str().unwrap()).unwrap();
            std::fs::write(dir.join("config.json"), "{}").unwrap();
        }
        for (spec, config) in [(b12(), CFG_12B), (b31(), CFG_31B)] {
            let d = dims(&spec).unwrap();
            let c = cfg(3);
            let plan = |dir: Option<&std::path::Path>, k, own_k| {
                let block = dir.map(|dir| BlockDraft::new(&G4DFlash::from_config_json(dir, config).unwrap(), k, &d).unwrap());
                let draft = (own_k > 0).then(|| Draft { d: assist(&d).decoder_dims(&d), k: own_k });
                Layout::plan(&d, 12_288, &Extra { draft, block, ..Default::default() }).unwrap()
            };
            let bare = plan(None, 0, 0);
            let without = state_of(&bare).unwrap();
            let mut names = vec![];
            for (dir, k, own_k) in [(&dirs[0], 7, 0), (&dirs[0], 7, 4), (&dirs[0], 4, 6), (&dirs[0], 4, 3), (&dirs[1], 7, 0)] {
                let l = plan(Some(dir), k, own_k);
                let of = state_of(&l).unwrap();
                of.check().unwrap();
                let bytes = |v: &[Span]| v.iter().map(|s| s.bytes()).sum::<u64>();
                let rings: Vec<Span> = l.block.as_ref().unwrap().kv.iter().flat_map(|kv| [kv.k, kv.v]).collect();
                assert_eq!((bytes(&of.drafter), bytes(&of.state)), (bytes(&rings), bare.rings.bytes()));
                assert!(rings.iter().all(|r| of.drafter[0].overlaps(*r) && !of.state[0].overlaps(*r)));
                // a kept position copies the whole allocation
                assert_eq!(of.each(), l.rings.bytes());
                assert_eq!(plan_kept(&c, &l, GIB, None).unwrap().slots_bytes, 3 * l.rings.bytes());
                // the target's part of a file is that of a load without a drafter
                assert_eq!(of.contents().layout(), without.contents().layout());
                let key = key(&c, false, &l);
                let (path, format) = key.drafter.as_ref().unwrap();
                names.push(of.contents().drafter(Some(path), format).unwrap());
            }
            assert!(!names[0].is_empty() && names[1..4].iter().all(|n| *n == names[0]) && names[4] != names[0], "{names:?}");
            // the size's own drafter adds nothing and is in no key
            let own = plan(None, 0, 6);
            assert!(state_of(&own).unwrap().drafter.is_empty() && key(&c, false, &own).drafter.is_none());
        }
        std::fs::remove_dir_all(&root).unwrap();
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
        c.prompt_store = crate::prompt_store::from_frame(("/prompts".into(), 0, 1 << 30, 0));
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
