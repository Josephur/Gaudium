//! The prefill recipe shapes every prompt a served model can be sent asks for.
//!
//! A family picks its prefill tiles with a step function: at row `pos`, with `left` prompt rows
//! still to run, a tile takes some rows and launches the recipes of one key (its width, the
//! chunks its attention reads, ...). The prefill runs that function; `--build-cache` runs it
//! over every prompt the configuration admits, through [`every_prompt`], and compiles the keys
//! it yields, so the shapes it prepares are the ones the prefill asks for and no second list of
//! shapes exists. Keys a family can not prepare off the card (too many, or reached only for a
//! reason a configuration does not fix) are reported by [`report`] instead.

use std::collections::BTreeSet;

/// Where a prompt's prefill can start. Either way the step function must see `left` only
/// through `left.min(cap)` (a tile never takes more than `cap` rows and picks its width from at
/// most `cap` rows ahead), which is what lets [`every_prompt`] skip the prompts' common tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Starts {
    /// At row 0 (no prefix reuse).
    Zero { cap: u64 },
    /// At any row (prefix reuse takes over any number of the prompt's first rows).
    Any { cap: u64 },
}

/// The width a prefill tile of `rows` prompt rows runs at: the next width of the ladder (8, 16,
/// 32, ... up to `tile`), so a prompt's last tile runs a recipe prepared ahead and never compiles
/// one inside the request; `rows` itself when the padded rows would not fit the `room` left in
/// the context. The padded rows are computed and written past the prompt's end, where the
/// family's decode writes each row before any read of it.
// TODO(rusty-bends-overhaul): rows <= width <= max(rows, tile), width <= room or width == rows,
// and a width that fits is a ladder width (padded_width(width, tile, u64::MAX) == width).
pub(crate) fn padded_width(rows: u64, tile: u64, room: u64) -> u64 {
    crate::verified::ik_tile_rows(rows, tile, room)
}

/// The prefill tile every family runs at a row with `left` prompt rows still to go and `room`
/// rows of context left after that row: `(rows it takes, width it runs at)`.
///
/// It takes `left.min(tile)` rows at the next ladder width ([`padded_width`]) when the padded
/// rows fit in `room`. When they do not (a prompt that ends within one tile of the context's
/// end), it takes the widest power of two of those rows unpadded and leaves the rest to the
/// tiles after it, so such a tail runs as a few power-of-two tiles (1, 2 and 4 below the ladder)
/// whose recipes are prepared ahead like the ladder's. With `pad == false` (a calibration load,
/// whose statistics take every row of a tile; a family form whose padded rows would reach a
/// state) it takes `left.min(tile)` rows unpadded, as every family did before the ladder.
// TODO(rusty-bends-overhaul): for left >= 1, 1 <= rows <= min(left, tile) and rows <= width;
// with pad, width <= room whenever left <= room, rows == min(left, tile) whenever width > rows, and
// width is a ladder width (padded_width(width, tile, u64::MAX) == width) or a power of two below 8.
pub(crate) fn ladder_tile(left: u64, tile: u64, room: u64, pad: bool) -> (u64, u64) {
    let rows = left.min(tile.max(1));
    if !pad || rows == 0 {
        return (rows, rows);
    }
    let width = padded_width(rows, tile, u64::MAX);
    if width <= room || room == 0 {
        // (`room == 0`: a tile past the context, which the caller refuses)
        return (rows, width);
    }
    // the widest power of two that fits: a ladder width from 8 up, else 1, 2 or 4
    let fit = rows.min(room);
    let p = 1u64 << (63 - fit.leading_zeros());
    (p, p)
}

/// Whether `width` is a width [`ladder_tile`] runs a padded tile at, or one of the power-of-two
/// tiles it splits a tail near the context's end into: the widths `--build-cache` prepares.
#[cfg(test)]
pub(crate) fn is_ladder_width(width: u64, tile: u64) -> bool {
    width > 0 && (padded_width(width, tile, u64::MAX) == width || width.is_power_of_two())
}

/// The keys a prefill of `len` rows from row `start` asks for, tile by tile (`step(pos, left)`
/// = rows the tile takes, its key).
pub(crate) fn walk<K>(start: u64, len: u64, step: &impl Fn(u64, u64) -> (u64, K)) -> Vec<K> {
    let mut out = Vec::new();
    let mut pos = start;
    while pos < len {
        let (took, key) = step(pos, len - pos);
        out.push(key);
        if took == 0 {
            // (a step that takes no row would never end; the prefill refuses it)
            break;
        }
        pos += took;
    }
    out
}

/// Every key a prefill of any prompt of `1..=max_prompt` rows asks for.
///
/// From row 0 a prompt of more than `cap` rows takes the same first tile as every other such
/// prompt, so the walks share a chain of positions (`front`); at each of them the prompts that
/// leave at most `cap` rows finish with a walk of their own, and the rest go on along the chain.
/// That visits every state of every walk once per chain position instead of once per prompt.
// TODO(rusty-bends-overhaul): with `Starts::Zero { cap }` the set equals the union of
// `walk(0, len)` over every `len` in 1..=max_prompt, for any step that sees `left` only through
// `left.min(cap)`; with `Starts::Any { cap }` it holds `step(pos, m)` for every
// `pos + m <= max_prompt`, `1 <= m <= cap`, which covers every state of every walk from any start.
pub(crate) fn every_prompt<K: Ord>(
    max_prompt: u64,
    starts: Starts,
    step: impl Fn(u64, u64) -> (u64, K),
) -> BTreeSet<K> {
    let mut out = BTreeSet::new();
    match starts {
        Starts::Zero { cap } => {
            let cap = cap.max(1);
            // prompts of at most `cap` rows
            for len in 1..=cap.min(max_prompt) {
                out.extend(walk(0, len, &step));
            }
            // `front`: a position some prompt reaches with more than `cap` rows left
            let mut front = 0u64;
            while front + cap < max_prompt {
                let (took, key) = step(front, cap);
                out.insert(key);
                if took == 0 {
                    break;
                }
                let next = front + took;
                // rows left after this tile: `cap + 1 - took ..= max_prompt - next`; the ones
                // that leave at most `cap` finish by a walk of their own
                let lo = (cap + 1).saturating_sub(took).max(1);
                let hi = cap.min(max_prompt - next);
                for left in lo..=hi {
                    out.extend(walk(next, next + left, &step));
                }
                front = next;
            }
        }
        Starts::Any { cap } => {
            for pos in 0..max_prompt {
                for m in 1..=cap.min(max_prompt - pos) {
                    out.insert(step(pos, m).1);
                }
            }
        }
    }
    out
}

/// Prints what `--build-cache` prepared of `what`'s prefill shapes: `prepared` keys for every
/// prompt of up to `max_prompt` rows, and each group of keys left to a first use with its reason.
pub(crate) fn report(what: &str, max_prompt: u64, prepared: usize, left: &[(usize, String)]) {
    eprintln!(
        "[gaudium] build-cache: {what} prefill: {prepared} shapes cover every prompt of 1..={max_prompt} rows{}",
        if left.iter().all(|(n, _)| *n == 0) { "" } else { "; compiled on first use:" }
    );
    for (n, why) in left.iter().filter(|(n, _)| *n > 0) {
        eprintln!("[gaudium] build-cache:   {n} shapes: {why}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ladder walk: tiles of `tile` rows, the rest in powers of two; key `(width, end / 8)`.
    fn ladder(tile: u64) -> impl Fn(u64, u64) -> (u64, (u64, u64)) {
        move |pos, left| {
            let t = if left >= tile { tile } else { 1u64 << (63 - left.leading_zeros()) };
            (t, (t, (pos + t).div_ceil(8)))
        }
    }

    #[test]
    fn a_walk_covers_its_prompt_tile_by_tile() {
        let w = ladder(16);
        assert_eq!(walk(0, 37, &w), vec![(16, 2), (16, 4), (4, 5), (1, 5)]);
        assert_eq!(walk(32, 37, &w), vec![(4, 5), (1, 5)]);
        assert!(walk(5, 5, &w).is_empty());
    }

    #[test]
    fn every_prompt_from_row_zero_is_the_union_of_the_walks() {
        let w_of = ladder;
        for (tile, max_prompt) in [(16, 100), (16, 16), (16, 15), (16, 17), (8, 200), (1, 9)] {
            let set = every_prompt(max_prompt, Starts::Zero { cap: tile }, &w_of(tile));
            let mut want = BTreeSet::new();
            for len in 1..=max_prompt {
                want.extend(walk(0, len, &w_of(tile)));
            }
            assert_eq!(set, want, "tile {tile} max {max_prompt}");
        }
        // a step that takes less than `cap` rows from a long prompt (a boundary it must not cross)
        let bounded = |pos: u64, left: u64| {
            let room = if pos < 40 { 40 - pos } else { 16 };
            let t = ladder(16)(pos, left.min(room)).0;
            (t, (t, pos + t))
        };
        let set = every_prompt(120, Starts::Zero { cap: 16 }, &bounded);
        let mut want = BTreeSet::new();
        for len in 1..=120 {
            want.extend(walk(0, len, &bounded));
        }
        assert_eq!(set, want);
    }

    /// Every tile the shared rule picks takes rows of the prompt, ends inside the context, and
    /// runs at a ladder width or one of the few power-of-two tiles a tail near the end splits
    /// into; a padded tile takes all the rows it can. Over every prompt length and start, the
    /// widths form a set of at most log2(tile) + 3.
    #[test]
    fn ladder_tiles_stay_in_the_context_and_use_a_handful_of_widths() {
        for (tile, max_ctx) in [(16u64, 70u64), (256, 4096 + 37), (200, 1000), (512, 4096), (1, 9)] {
            let mut widths = BTreeSet::new();
            for start in 0..max_ctx.min(600) {
                for len in start + 1..=max_ctx.min(start + 3 * tile + 9) {
                    let mut pos = start;
                    while pos < len {
                        let left = len - pos;
                        let (rows, w) = ladder_tile(left, tile, max_ctx - pos, true);
                        assert!(rows >= 1 && rows <= left.min(tile) && rows <= w, "{tile} {start} {len} {pos}");
                        assert!(pos + w <= max_ctx, "{tile} {start} {len} {pos}: {w}");
                        assert!(is_ladder_width(w, tile), "{tile}: {w}");
                        if w > rows {
                            assert_eq!(rows, left.min(tile));
                            assert_eq!(w, padded_width(rows, tile, u64::MAX));
                        }
                        // unpadded: the same as before the ladder
                        assert_eq!(ladder_tile(left, tile, max_ctx - pos, false), (left.min(tile), left.min(tile)));
                        widths.insert(w);
                        pos += rows;
                    }
                }
            }
            assert!(widths.len() as u64 <= 64 - tile.leading_zeros() as u64 + 3, "{tile}: {widths:?}");
        }
        // a tail with room runs padded; the same tail at the context's end splits
        assert_eq!(ladder_tile(300, 512, 10_000, true), (300, 512));
        assert_eq!(ladder_tile(300, 512, 300, true), (256, 256));
        assert_eq!(ladder_tile(44, 512, 44, true), (32, 32));
        assert_eq!(ladder_tile(3, 512, 3, true), (2, 2));
        assert_eq!(ladder_tile(3, 512, 8, true), (3, 8));
    }

    #[test]
    fn every_prompt_from_any_row_covers_every_walk_from_every_start() {
        let w = ladder(16);
        let set = every_prompt(60, Starts::Any { cap: 16 }, &w);
        for start in 0..60 {
            for len in start + 1..=60 {
                for k in walk(start, len, &w) {
                    assert!(set.contains(&k), "{k:?} of {start}..{len}");
                }
            }
        }
        // and nothing a walk does not reach
        let mut reached = BTreeSet::new();
        for start in 0..60 {
            for len in start + 1..=60 {
                reached.extend(walk(start, len, &w));
            }
        }
        assert_eq!(set, reached);
    }
}
