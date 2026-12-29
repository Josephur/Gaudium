//! The prefill of a prompt with images (child module of `gemma4`).
//!
//! - **Image rows** take their soft tokens: a tile with image rows runs the embedding stage
//!   `g_g4_embed_vis_T<t>` (the token embedding times a keep flag, plus a gather from the feature
//!   buffer), and its ids carry the pad id at image rows (what the small sizes' per-layer inputs
//!   gather there, as the reference does).
//! - **Two-way image blocks** (the sizes with `use_bidirectional_attention: "vision"`): in a
//!   sliding layer a row of an image block attends the rest of its block as well. A tile whose
//!   block runs into later tiles prefills with them as one *unit*, layer by layer: at every
//!   sliding layer the later tiles' keys go into the ring first (`g_g4_skv_T<t>`), then every tile
//!   of the unit runs the layer with the ring softmax that extends each row's window to the end of
//!   its block (`g_g4_sx_T<t>`, `ext`). Global layers stay causal and run tile by tile. A unit
//!   never holds more rows than the ring keeps beside the window (`g4u_fits`, checked at load for
//!   the largest unit), so the ring stays the text ring and the decode step is unchanged. A tile of
//!   a unit is final when every block over it ends inside the unit (`g4u_final`); the next unit
//!   starts at the first tile that is not.
//!
//! Positions stay `0, 1, 2, ...` in this family (no multi-axis positions): a row's RoPE position
//! is its KV slot. Text-only requests never come here and launch what they launched before.

use super::vision::graphs::build_embed_vis_graph;
use super::*;
use crate::verified::{
    g4u_cross, g4u_final, g4u_fits, g4u_join, g4u_overlaps, g4u_two_way, g4u_unit_tiles, g4v_add_part,
};
#[cfg(test)]
use crate::verified::{g4u_ext, g4u_in_block};

/// The vision recipes of the decoder, by kind and tile rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum VisRecipe {
    Embed,
    SlidingExt,
    SlidingKv,
}

/// What the decoder's plan holds for image input.
#[derive(Debug, Clone)]
pub(super) struct VisLoad {
    pub geo: vision::run::G4vGeo,
    /// Image rows attend their block both ways in the sliding layers.
    pub bidir: bool,
    /// Tiles a unit may hold (1 without two-way blocks).
    pub unit_tiles: u64,
}

impl VisLoad {
    /// The decoder side of the image path for tiles of `tile` rows, or the reason the
    /// configuration cannot take images.
    pub fn new(geo: vision::run::G4vGeo, spec: &ModelSpec, d: &G4Dims, tile: u64) -> Result<Self, String> {
        let bidir = spec
            .gemma4
            .as_ref()
            .is_some_and(|g| g.bidirectional_vision);
        let mut unit_tiles = 1;
        if bidir {
            if d.first_shared < d.n_layers {
                return Err("two-way image blocks with layers that share keys are not implemented".into());
            }
            // the tiles the largest block reaches from any row of a tile (its first tile included)
            let block = super::vision::soft_budget(&geo.spec);
            unit_tiles = g4u_unit_tiles(tile, block);
            if !g4u_fits(d.ring, d.window, unit_tiles * tile) {
                return Err(format!(
                    "an image block of {block} rows reaches {unit_tiles} prefill tiles of {tile} rows: with a window of {} that needs more than the {}-slot ring",
                    d.window, d.ring
                ));
            }
        }
        Ok(Self {
            geo,
            bidir,
            unit_tiles,
        })
    }

    /// The decoder graphs of the image path at the planned tile (for the plan's scratch sizes).
    pub fn sizing_graphs(&self, d: &G4Dims, tile: u64, lmax: u64) -> Vec<GraphBuilder> {
        let mut v = vec![build_embed_vis_graph(d, self.geo.feat_cols, tile, &[])];
        if self.bidir {
            v.push(build_sliding_vis_graph(d, tile, lmax, false, &[]));
            v.push(build_sliding_vis_graph(d, tile, lmax, true, &[]));
        }
        v
    }
}

/// Arena bytes of the buffers of `extra` unit tiles beyond the first: two layer buffers of
/// `x_bytes`, ids and extension table of `ids_bytes`, a cursor (each as its sub-allocation takes
/// it, `g4v_add_part`).
pub(super) fn unit_bytes(extra: u64, x_bytes: u64, ids_bytes: u64) -> u64 {
    let mut t = 0u64;
    for _ in 0..extra {
        for b in [x_bytes, x_bytes, ids_bytes, PF_CURSOR_BYTES, ids_bytes] {
            t = g4v_add_part(t, b);
        }
    }
    t
}

/// One prefill tile of an image request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Tile {
    pub pos: u64,
    pub t: u64,
}

impl Tile {
    pub fn end(&self) -> u64 {
        self.pos + self.t
    }
}

/// The prompt's tiles of at most `tile` rows.
pub(super) fn split_tiles(len: u64, tile: u64) -> Vec<Tile> {
    let mut tiles = Vec::new();
    let mut pos = 0u64;
    while pos < len {
        let t = tile_rows(len - pos, tile);
        tiles.push(Tile { pos, t });
        pos += t;
    }
    tiles
}

/// The rows of the prefill tile with `left` prompt rows to go: a full tile, or the prompt's last
/// rows (an image prompt's units run them unpadded).
pub(super) fn tile_rows(left: u64, tile: u64) -> u64 {
    left.min(tile)
}

/// The text prefill tile at row `pos` with `left` prompt rows to go, as the prefill runs it: the
/// prompt rows it takes and its width, by the rule every family shares
/// (`prefill_shapes::ladder_tile`): [`tile_rows`] rows at the next ladder width when `pad` and the
/// padding fits in the `max_ctx`-row context, the widest power of two of them when it does not
/// (a tail at the context's end runs as a few such tiles), [`tile_rows`] unpadded without `pad`.
/// It sees `left` only through `left.min(tile)`.
///
/// The padded rows are computed and written past the prompt's end, and nothing reads them: the
/// global caches' rows there are each written by the decode step of their position before any
/// read; a windowed layer's ring holds the window beside a whole tile ([`ring_keeps_window`]), so
/// a padded row's slot never holds a row a later step reads; the head reads the last prompt row.
pub(super) fn text_tile_at(pos: u64, left: u64, tile: u64, max_ctx: u64, pad: bool) -> (u64, u64) {
    crate::engine::prefill_shapes::ladder_tile(left, tile, max_ctx.saturating_sub(pos), pad)
}

/// Whether a windowed layer's ring of `ring` slots keeps every row of the `window` a step reads
/// while a prefill tile of up to `tile` rows writes it: `ring >= window + tile - 1`, the load's
/// own sizing (a padded tile is never wider than a full one).
// TODO(rusty-bends-overhaul): with ring >= window + tile - 1, the slots a tile of width t <= tile
// at row pos writes never hold a row in [pos + 1 - window, pos + rows] other than their own.
#[cfg(test)]
pub(super) fn ring_keeps_window(ring: u64, window: u64, tile: u64) -> bool {
    window.checked_add(tile).is_some_and(|w| ring + 1 >= w)
}

/// The largest end of the image blocks (`(first row, rows)`) over the rows `[a, b)` (0: none).
pub(super) fn block_end(blocks: &[(usize, usize)], a: u64, b: u64) -> u64 {
    blocks
        .iter()
        .filter(|&&(s, n)| g4u_overlaps(s as u64, n as u64, a, b))
        .map(|&(s, n)| (s + n) as u64)
        .max()
        .unwrap_or(0)
}

/// One prefill unit: its tiles (indices), the end of its rows, whether it runs the two-way
/// form, and the tile the next unit starts at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Unit {
    pub tiles: Vec<usize>,
    pub end: u64,
    pub two_way: bool,
    pub next: usize,
}

/// The unit that starts at tile `i`: the tile, and the later tiles an image block runs into
/// (`g4u_cross`, while the plan holds buffers for them, `g4u_join`); it runs the two-way form
/// when a block lies over one of its tiles (`g4u_two_way`). The next unit starts at the first of
/// its tiles that is not final (`g4u_final`), else behind it. Refused when even the first tile
/// is not final (a block longer than a unit reaches).
pub(super) fn plan_unit(
    tiles: &[Tile],
    blocks: &[(usize, usize)],
    i: usize,
    bidir: bool,
    max_tiles: u64,
) -> Result<Unit, String> {
    let mut unit = vec![i];
    while let Some(&last) = unit.last() {
        let end = tiles[last].end();
        // the blocks over the unit's last row (a tile holds at least one row)
        let cross = g4u_cross(bidir, last as u64 + 1, tiles.len() as u64, block_end(blocks, end - 1, end), end);
        if !g4u_join(cross, unit.len() as u64, max_tiles) {
            break;
        }
        unit.push(last + 1);
    }
    let end = tiles[*unit.last().expect("one tile")].end();
    let over = unit
        .iter()
        .map(|&j| block_end(blocks, tiles[j].pos, tiles[j].end()))
        .max()
        .unwrap_or(0);
    let two_way = g4u_two_way(bidir, over);
    let next = unit
        .iter()
        .copied()
        .find(|&j| !g4u_final(two_way, block_end(blocks, tiles[j].pos, tiles[j].end()), end))
        .unwrap_or(unit[unit.len() - 1] + 1);
    if next == i {
        return Err(format!(
            "an image block from row {} runs past the {max_tiles} tiles a prefill unit holds",
            tiles[i].pos
        ));
    }
    Ok(Unit {
        tiles: unit,
        end,
        two_way,
        next,
    })
}

/// Positions after its own that the row at `p` attends in a unit ending at `unit_end`.
#[cfg(test)]
pub(super) fn row_ext(blocks: &[(usize, usize)], p: u64, unit_end: u64) -> u64 {
    let blk = blocks
        .iter()
        .find(|&&(s, n)| g4u_in_block(s as u64, n as u64, p));
    g4u_ext(blk.is_some(), p, blk.map_or(0, |&(s, n)| (s + n) as u64), unit_end)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the planner over a prompt and checks what the prefill relies on: every unit fits the
    /// ring, never holds more tiles than planned, makes progress, every row's extension stays in
    /// its unit and inside its own block, and every tile is eventually run in a unit where it
    /// is final.
    fn walk(len: u64, tile: u64, blocks: &[(usize, usize)], ring: u64, w: u64) -> Vec<Unit> {
        let tiles = split_tiles(len, tile);
        let block = blocks.iter().map(|b| b.1 as u64).max().unwrap_or(1);
        let max_tiles = g4u_unit_tiles(tile, block);
        assert!(g4u_fits(ring, w, max_tiles * tile));
        let mut done = vec![false; tiles.len()];
        let mut units = Vec::new();
        let mut i = 0;
        while i < tiles.len() {
            let u = plan_unit(&tiles, blocks, i, true, max_tiles).unwrap();
            assert!(u.tiles.len() as u64 <= max_tiles);
            assert!(u.next > i);
            let rows = u.end - tiles[u.tiles[0]].pos;
            assert!(g4u_fits(ring, w, rows));
            for &j in &u.tiles {
                for p in tiles[j].pos..tiles[j].end() {
                    let e = row_ext(blocks, p, u.end);
                    assert!(p + e < u.end);
                    if let Some(&(s, n)) = blocks.iter().find(|&&(s, n)| s as u64 <= p && p < (s + n) as u64) {
                        assert!(p + e < (s + n) as u64);
                        // a final tile's rows see their whole block
                        if j < u.next {
                            assert_eq!(p + e + 1, (s + n) as u64, "row {p}");
                        }
                    } else {
                        assert_eq!(e, 0);
                    }
                }
                if j < u.next {
                    done[j] = true;
                }
            }
            i = u.next;
            units.push(u);
        }
        assert!(done.iter().all(|&d| d));
        units
    }

    #[test]
    fn one_image_over_a_tile_boundary_is_one_unit() {
        // 298 rows: a block of 260 rows from row 5 crosses the boundary of 256-row tiles
        let u = walk(298, 256, &[(5, 260)], 2048, 1024);
        assert_eq!(u.len(), 1);
        assert_eq!(u[0].tiles, vec![0, 1]);
        assert!(u[0].two_way);
    }

    #[test]
    fn small_tiles_and_back_to_back_images() {
        // blocks over three 128-row tiles each, and two images with one text row between
        walk(1200, 128, &[(100, 280), (382, 280), (700, 266)], 2048, 1024);
        walk(1200, 16, &[(3, 280), (290, 280)], 2048, 1024);
        let u = walk(600, 256, &[(10, 200)], 2048, 1024);
        // a block inside the first tile: units of one tile
        assert!(u.iter().all(|u| u.tiles.len() == 1));
    }

    #[test]
    fn a_text_prompt_never_runs_two_way() {
        let u = walk(1000, 256, &[], 2048, 1024);
        assert!(u.iter().all(|u| !u.two_way && u.tiles.len() == 1));
    }

    #[test]
    fn causal_sizes_move_tile_by_tile_over_a_block_boundary() {
        // a size whose image rows attend causally: one tile per unit, every tile final, also
        // when an image block runs over the tile's end, and whatever tile buffers are planned
        let tiles = split_tiles(700, 256);
        let blocks = [(200, 280)];
        for max_tiles in [1, 3] {
            let mut i = 0;
            let mut seen = 0;
            while i < tiles.len() {
                let u = plan_unit(&tiles, &blocks, i, false, max_tiles).unwrap();
                assert_eq!(u.tiles, vec![i]);
                assert!(!u.two_way);
                assert_eq!(u.next, i + 1);
                i = u.next;
                seen += 1;
            }
            assert_eq!(seen, tiles.len());
        }
    }

    #[test]
    fn unit_tiles_cover_the_largest_block() {
        for (t, b) in [(256, 280), (256, 1), (128, 280), (16, 280), (1, 0), (1, 280), (512, 280)] {
            let n = g4u_unit_tiles(t, b);
            assert!(n >= 1);
            // a block of b rows from the last row of a tile ends inside n tiles
            assert!(t - 1 + b <= n * t, "t {t} b {b}: {n} tiles");
        }
    }

    #[test]
    fn a_block_longer_than_the_planned_unit_is_refused() {
        let tiles = split_tiles(2000, 128);
        assert!(plan_unit(&tiles, &[(10, 900)], 0, true, 3).is_err());
    }
}
