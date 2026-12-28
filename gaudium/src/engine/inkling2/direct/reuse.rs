//! Prompt reuse of Inkling 2 Direct on the code every Direct family shares:
//! this file describes the family's state (`engine/direct_state.rs`).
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
use crate::engine::direct_host::SavedRows;
use crate::engine::direct_state::{FileKey, PromptState};
use crate::engine::inkling2::IkDims;
use crate::engine::EngineConfig;
use g2cf_exec::arena::{Arena, Span};
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, String>;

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

/// The state of the load `plan` describes, whose buffers lie at `at` in the allocation `within`: that of
/// `place`, or of the buffers the prompts are read on. (A drafter's rings are the checkpoint's own, so they
/// are state like the target's.)
// TODO(rusty-bends-overhaul): the state and the append-only caches are every K/V and history buffer of the
// plan, each in exactly one of the two.
pub(super) fn state(d: &IkDims, plan: &Plan, at: &BTreeMap<String, Span>, place: Option<Place>, within: Span) -> Result<PromptState> {
    // (by name, as a file holds them: the addresses follow the context of the load)
    let (mut state, mut own, mut wide) = (vec![], vec![], vec![]);
    for name in plan.buffers.keys().filter(|n| plan::of(n).0 == place) {
        let to = match class(d, name) {
            // (the caches whose rows hold every head of a position, and those that keep each head's apart)
            Class::Cache | Class::Park if plan::heads_in_a_row(name) => &mut wide,
            Class::Cache | Class::Park => &mut own,
            Class::Ring => &mut state,
            Class::Weight | Class::Act | Class::Kept => continue,
        };
        to.push(*at.get(name).ok_or_else(|| format!("{WHAT}: {name} has no place"))?);
    }
    let held = if let Some(Place::Shelf(_)) = place { plan.keep.rows } else { plan.max_ctx };
    // (a load without shelves has no such caches, and no rows of them)
    let form = |caches: Vec<Span>, heads: u64| {
        let bytes = caches.first()?.bytes();
        Some(SavedRows { caches, chunk_rows: d.chunk, heads, row_bytes: bytes / (heads * plan::chunks(d, held) * d.chunk), block: block(d) })
    };
    Ok(PromptState {
        what: WHAT,
        rows: [form(own, d.nkv), form(wide, 1)].into_iter().flatten().collect(),
        chunk_rows: d.chunk,
        state,
        drafter: vec![],
        every: interval(d, plan.tile),
        group: interval(d, MIN_TILE),
        packed: Some(within),
    })
}

/// [`state`] before the card is opened: the sizes are the load's, the addresses are not.
pub(super) fn planned(d: &IkDims, plan: &Plan) -> Result<PromptState> {
    const BASE: u64 = 0x1001_6000_8000_0000;
    let mut arena = Arena::hbm(BASE, 256 << 30).map_err(|e| e.to_string())?;
    let at = plan.buffers.iter().map(|(name, &bytes)| {
        Ok((name.clone(), arena.persistent(super::bind::up(bytes)?, super::bind::ALIGN).map_err(|e| e.to_string())?))
    });
    let at = at.collect::<Result<_>>()?;
    state(d, plan, &at, None, arena.backing())
}

/// The key of the files of a load: all that decides the bytes behind a prompt tile but the tokens.
pub(super) fn key<'a>(d: &IkDims, plan: &Plan, cfg: &'a EngineConfig) -> FileKey<'a> {
    FileKey {
        engine: "Inkling 2 Direct 3",
        switches: &["GAUDIUM_DIRECT_", "GAUDIUM_IK_"],
        kernels: &cfg.kernels_dir,
        target: &cfg.model_dir,
        facts: vec![
            ("prompt tiles", format!("{} rows, positions {} apart", plan.tile, interval(d, plan.tile))),
            ("weights", if d.fp8_banks { "BF16, FP8 experts" } else { "as the checkpoint stores them" }.into()),
            ("K/V", if d.kv_fp8 { "FP8" } else { "BF16" }.into()),
            ("drafter", if d.drafter.is_some() { "the checkpoint's" } else { "none" }.into()),
        ],
        drafter: None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::plan::{self, MAX_TILE, MIN_TILE};
    use super::*;
    use crate::engine::direct_prefix;
    use crate::engine::direct_state::tile_end;
    use crate::engine::shared::prefix_cache::{PrefixCache, Reuse};
    use crate::engine::inkling2::{packer::IkExpertFmt, tests::mini, IK_CHUNK};

    fn load(max_ctx: u64, tile: u64) -> (IkDims, Plan, PromptState) {
        let fmts = (0..24).map(|l| if l % 6 == 5 { IkExpertFmt::W8 } else { IkExpertFmt::W4 }).collect();
        let d = IkDims::from_spec(&mini(), MAX_TILE).unwrap().with_routed(true, fmts).with_pieces();
        let p = plan::build(&d, max_ctx, tile).unwrap();
        let s = planned(&d, &p).unwrap();
        (d, p, s)
    }

    #[test]
    fn the_state_is_every_cache_ring_and_history_once() {
        for max_ctx in [4 * IK_CHUNK, 256 * IK_CHUNK] {
            let (d, p, s) = load(max_ctx, MAX_TILE);
            assert_eq!(s.each(), p.rings);
            assert_eq!(s.rows.iter().flat_map(|p| &p.caches).map(|c| c.bytes()).sum::<u64>(), p.kv);
            s.check().unwrap();
            assert_eq!(s.caches().unwrap().chunks, max_ctx / IK_CHUNK);
            // a row of a key cache is one of each K/V head, 128 BF16 channels wide, and one of a value
            // cache holds all of them
            let [keys, values] = &s.rows[..] else { panic!("two forms of caches") };
            assert_eq!((keys.heads, keys.row_bytes, keys.block), (d.nkv, 256, 128));
            assert_eq!((values.heads, values.row_bytes, values.block), (1, 256 * d.nkv, 128));
            assert_eq!(keys.caches.len(), values.caches.len());
            s.rows.iter().for_each(|p| assert!(p.layout(s.every).is_ok()));
        }
    }

    /// A file holds the same bytes whatever the context of the load that writes it: the same caches,
    /// rings and histories in the same order.
    #[test]
    fn a_file_is_the_same_for_every_context() {
        let of = |ctx| {
            let (d, p, s) = load(ctx, MAX_TILE);
            let names: Vec<String> = p.buffers.keys().filter(|n| class(&d, n) == Class::Ring).cloned().collect();
            let sizes: Vec<u64> = s.state.iter().map(|s| s.bytes()).collect();
            assert_eq!(sizes.len(), names.len());
            assert_eq!(s.every % s.group, 0);
            (names, sizes, s.contents().layout())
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
                    let plan = PrefixCache::new(s.every, 3, 0, true, max_ctx).plan(&prompt, &[], reuse, false);
                    let (mut pos, mut ends, mut widest_read) = (0, Vec::new(), 0);
                    while pos < len {
                        let widest = plan::tile_rows(&d, p.tile, max_ctx, pos, &bucket);
                        let end = tile_end(&plan, s.every, pos, len);
                        let rows = plan::tile_at(end - pos, widest, max_ctx - pos).0;
                        (pos, widest_read) = (pos + rows, widest_read.max(rows));
                        ends.push(pos);
                    }
                    assert!(plan.captures.iter().all(|c| ends.contains(&(c.0 * s.every))), "{ends:?} without {:?}", plan.captures);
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
            assert!(s.every >= tile && s.every % block(&d) == 0 && d.chunk % s.every == 0);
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
            for len in [s.every + 1, 3 * s.every - 1, max_ctx / 2 + 77, max_ctx - 1] {
                let cold = ends(0, len);
                for at in [s.every, (len - 1) / s.every * s.every] {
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
        assert_eq!((park.slot_rows() % s.chunk_rows, park.state_bytes), (0, s.each()));
    }

    /// The copies of a kept position take few enough commands to prepare for several positions.
    #[test]
    fn a_kept_position_takes_few_copies() {
        for max_ctx in [4 * IK_CHUNK, 256 * IK_CHUNK] {
            let (_, p, s) = load(max_ctx, MAX_TILE);
            let mut arena = Arena::hbm(0x1001_6000_8000_0000, 256 << 30).unwrap();
            let all = arena.persistent(p.total().unwrap(), 4096).unwrap();
            let place = arena.persistent(s.each(), 4096).unwrap();
            let mut live = s.state.clone();
            live.sort_by_key(|s| s.address());
            let t = direct_prefix::transfers(&direct_prefix::moves(&live, place).unwrap(), [all, place]).unwrap();
            assert_eq!(t.iter().map(|t| t.rows * t.width).sum::<u64>(), s.each());
            eprintln!("{} spans of {:.1} MiB in {} copies, {} programs", live.len(), s.each() as f64 / 1048576.0, t.len(), direct_prefix::program_starts(&t).len());
            assert!(t.len() <= live.len());
        }
    }
}
