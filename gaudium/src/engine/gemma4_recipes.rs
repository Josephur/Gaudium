//! The decoder's prefill recipes a request launches (child module of `gemma4`).
//!
//! A load compiles the recipes every request needs (the readout head, the first decode step, the
//! drafter's first steps, the image path at its largest size). Other recipes depend on a
//! request: the rows of its last prefill tile, the tiles that hold image rows, the units of
//! two-way image blocks, the chunk count its context reaches, the patch count of each image.
//! They compile on first use. The prefill picks them through the functions below.

use super::units::{Tile, VisRecipe};
use super::vision::graphs::build_embed_vis_graph;
use super::*;
use crate::verified::{g4u_embed_image, g4u_layer_plain, ikv_feat_row};

/// A recipe of the decoder's prefill, by kind and tile rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum PfRecipe {
    /// The embedding stage of a text tile.
    Embed(u64),
    /// The final norm over the last tile.
    Final(u64),
    /// A layer kind's recipe: `(kind, rows, chunks a global layer reads)`.
    Layer(G4LayerKind, u64, u64),
    /// The image path's decoder recipes (the embedding of image rows, the two-way sliding layer
    /// and its key write).
    Vis(VisRecipe, u64),
}

/// The key a load keeps a layer recipe under: a sliding layer reads no global chunks, so one
/// recipe serves every chunk count.
pub(super) fn layer_key(kind: G4LayerKind, t: u64, nch: u64) -> (G4LayerKind, u64, u64) {
    (kind, t, if kind.is_global() { nch } else { 0 })
}

/// Chunks of the global caches a prefill tile that ends at row `end` reads (the verified
/// `g4u_tile_chunks`: the chunks of its keys, at least one, at most the cache's).
pub(super) fn tile_chunks(end: u64, max_chunks: u64) -> u64 {
    crate::verified::g4u_tile_chunks(end, G4_CHUNK, max_chunks)
}

/// The embedding stage of a tile of `t` rows: the image one when it holds image rows (the
/// verified `g4u_embed_image`).
pub(super) fn embed_recipe(has_img: bool, t: u64) -> PfRecipe {
    if g4u_embed_image(has_img) {
        PfRecipe::Vis(VisRecipe::Embed, t)
    } else {
        PfRecipe::Embed(t)
    }
}

/// Whether a layer of kind `kind` in a unit runs the plain layer recipe (the verified
/// `g4u_layer_plain`); otherwise it runs the image recipes (the later tiles' key write and the
/// extended softmax).
pub(super) fn layer_plain(two_way: bool, kind: G4LayerKind) -> bool {
    g4u_layer_plain(two_way, !kind.is_global())
}

/// The layer recipes of a tile of `t` rows that reads `nch` chunks: each layer kind's plain
/// recipe or the image recipes, as `layer_plain` says.
pub(super) fn layer_recipes(kinds: &[G4LayerKind], t: u64, nch: u64, two_way: bool) -> Vec<PfRecipe> {
    let mut v: Vec<PfRecipe> = kinds
        .iter()
        .filter(|&&k| layer_plain(two_way, k))
        .map(|&k| PfRecipe::Layer(k, t, nch))
        .collect();
    if kinds.iter().any(|&k| !layer_plain(two_way, k)) {
        v.push(PfRecipe::Vis(VisRecipe::SlidingExt, t));
        v.push(PfRecipe::Vis(VisRecipe::SlidingKv, t));
    }
    v
}

/// Whether the tile `tl` holds image rows (`fidx`: every prompt row's feature column).
pub(super) fn tile_has_image(fidx: &[i32], tl: Tile) -> bool {
    let text_col = ikv_feat_row(false, 0) as i32;
    let (p0, t) = (tl.pos as usize, tl.t as usize);
    fidx[p0..p0 + t].iter().any(|&f| f != text_col)
}

/// The graph of a prefill recipe (`elf`: the decoder's kernel fingerprints; `vis`: the feature
/// buffer's columns and the image path's fingerprints, which its decoder recipes carry too).
pub(super) fn pf_graph(
    d: &G4Dims,
    lmax: u64,
    elf: &[(String, String)],
    vis: Option<(u64, &[(String, String)])>,
    r: PfRecipe,
) -> Result<GraphBuilder, String> {
    Ok(match r {
        PfRecipe::Embed(t) => build_embed_graph(d, t, elf),
        PfRecipe::Final(t) => build_final_graph(d, t, elf),
        PfRecipe::Layer(kind, t, nch) => build_layer_graph(d, kind, t, lmax, nch, elf),
        PfRecipe::Vis(kind, t) => {
            let (cols, vis_elf) = vis.ok_or("an image recipe without image input")?;
            let mut e = elf.to_vec();
            e.extend_from_slice(vis_elf);
            match kind {
                VisRecipe::Embed => build_embed_vis_graph(d, cols, t, &e),
                VisRecipe::SlidingExt => build_sliding_vis_graph(d, t, lmax, false, &e),
                VisRecipe::SlidingKv => build_sliding_vis_graph(d, t, lmax, true, &e),
            }
        }
    })
}

pub(in crate::engine) use crate::engine::graph_shared::step_buckets;

#[cfg(test)]
mod tests {
    use super::super::units::text_tile_at;
    use super::*;
    use std::collections::BTreeSet;

    /// A text prompt's tiles as the prefill runs them: each tile's first row and width (a padded
    /// tail is wider than the rows it takes).
    fn text_tiles(len: u64, tile: u64, max_ctx: u64) -> Vec<Tile> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < len {
            let (rows, t) = text_tile_at(pos, len - pos, tile, max_ctx, true);
            out.push(Tile { pos, t });
            pos += rows;
        }
        out
    }

    /// The tiles of a text prompt, for every length up to the context. Every width is a ladder
    /// width or a smaller ladder piece of a tail at the context's end; a padded tile takes exactly
    /// the prompt's rows, ends inside the context, and is the narrowest ladder width that holds
    /// them.
    #[test]
    fn a_text_prompt_runs_a_handful_of_ladder_widths() {
        for (max_ctx, tile) in [(2 * G4_CHUNK, 256u64), (3 * G4_CHUNK, 128), (G4_CHUNK, 200)] {
            let ladder = |t: u64| crate::engine::prefill_shapes::padded_width(t, tile, u64::MAX) == t;
            let mut widths = BTreeSet::new();
            for len in 1..=max_ctx {
                let mut pos = 0;
                for tl in text_tiles(len, tile, max_ctx) {
                    assert_eq!(tl.pos, pos);
                    let left = (len - pos).min(tile);
                    let (rows, _) = text_tile_at(pos, len - pos, tile, max_ctx, true);
                    assert!(rows >= 1 && rows <= left && tl.t >= rows && tl.t <= tile && tl.end() <= max_ctx, "len {len}: {tl:?}");
                    if ladder(left) || tl.t != rows {
                        assert!(ladder(tl.t) && (tl.t == 8 || tl.t == tile || tl.t / 2 < rows), "len {len}: {tl:?}");
                        assert_eq!(rows, left);
                    } else {
                        // a piece of a tail whose padding would pass the context
                        assert!(pos + crate::engine::prefill_shapes::padded_width(left, tile, u64::MAX) > max_ctx);
                        assert!(crate::engine::prefill_shapes::is_ladder_width(tl.t, tile), "len {len}: {tl:?}");
                    }
                    widths.insert(tl.t);
                    pos += rows;
                }
                assert_eq!(pos, len);
            }
            // a prompt's tails are a handful of widths, not one per row count
            assert!(widths.len() as u64 <= 64 - tile.leading_zeros() as u64 + 3, "{widths:?}");
        }
    }

    /// Rows a padded tile writes past the prompt's end are never read: simulated on the two
    /// stores a prefill tile writes (a windowed layer's ring of the load's size, and the global
    /// cache), a decode that then runs from the prompt's end sees in every slot it reads the row
    /// it expects.
    #[test]
    fn padded_rows_are_never_read_by_the_decode_that_follows() {
        for (window, tile) in [(16u64, 8u64), (16, 32), (24, 16)] {
            let ring = (window + tile - 1).next_power_of_two();
            assert!(super::super::units::ring_keeps_window(ring, window, tile));
            assert!(!super::super::units::ring_keeps_window(window + tile - 2, window, tile));
            let max_ctx = 6 * tile + 5;
            for len in 1..=max_ctx {
                // `Some(r)`: the slot holds row r's keys (`None`: unwritten); a padded row holds
                // a stranger's (`u64::MAX`)
                let mut ring_slots = vec![None; ring as usize];
                let mut global = vec![None; max_ctx as usize];
                let mut pos = 0;
                while pos < len {
                    let (rows, t) = text_tile_at(pos, len - pos, tile, max_ctx, true);
                    // within the tile, every real row reads the window behind it before the
                    // padded rows matter (causal: they come after it)
                    for r in pos..pos + rows {
                        for q in r.saturating_sub(window - 1)..=r {
                            if q < pos {
                                assert_eq!(ring_slots[(q % ring) as usize], Some(q), "len {len} row {r}");
                            }
                        }
                    }
                    for r in pos..pos + t {
                        let who = if r < len { r } else { u64::MAX };
                        ring_slots[(r % ring) as usize] = Some(who);
                        global[r as usize] = Some(who);
                    }
                    pos += rows;
                }
                // decode: each step writes its row, then reads the window and the whole cache
                for p in len..max_ctx.min(len + 2 * tile) {
                    ring_slots[(p % ring) as usize] = Some(p);
                    global[p as usize] = Some(p);
                    for q in p.saturating_sub(window - 1)..=p {
                        assert_eq!(ring_slots[(q % ring) as usize], Some(q), "len {len} step {p} ring");
                    }
                    for q in 0..=p {
                        assert_eq!(global[q as usize], Some(q), "len {len} step {p} cache");
                    }
                }
            }
        }
    }

    #[test]
    fn a_text_tail_pads_up_the_ladder_or_splits_at_the_contexts_end() {
        let widths = |len, max_ctx| text_tiles(len, 256, max_ctx).iter().map(|tl| tl.t).collect::<Vec<_>>();
        // the 44-row tail runs at the ladder's 64
        assert_eq!(widths(300, 2 * G4_CHUNK), [256, 64]);
        // a tile past the first chunk reads two
        let tiles = text_tiles(4097, 256, 2 * G4_CHUNK);
        assert_eq!(tiles.iter().map(|tl| tile_chunks(tl.end(), 2)).collect::<Vec<_>>(), [vec![1; 16], vec![2]].concat());
        assert_eq!(tiles.last().unwrap().t, 8);
        // a tail whose padding would pass the context splits into smaller ladder tiles (31 tiles,
        // then 153 rows with 156 rows of room: 128, 16, 8 and 1 rows)
        assert_eq!(widths(2 * G4_CHUNK - 103, 2 * G4_CHUNK - 100), [vec![256; 31], vec![128, 16, 8, 1]].concat());
    }

    #[test]
    fn a_two_way_unit_runs_its_sliding_layers_with_the_image_recipes() {
        let kinds = [G4LayerKind::Sliding, G4LayerKind::Global];
        assert_eq!(
            layer_recipes(&kinds, 64, 3, true),
            vec![
                PfRecipe::Layer(G4LayerKind::Global, 64, 3),
                PfRecipe::Vis(VisRecipe::SlidingExt, 64),
                PfRecipe::Vis(VisRecipe::SlidingKv, 64),
            ]
        );
        assert_eq!(layer_recipes(&kinds, 64, 3, false).len(), 2);
        // a sliding layer is kept under one key whatever the chunk count
        assert_eq!(layer_key(G4LayerKind::Sliding, 8, 5), layer_key(G4LayerKind::Sliding, 8, 0));
        assert_eq!(layer_key(G4LayerKind::Global, 8, 5), (G4LayerKind::Global, 8, 5));
    }

    #[test]
    fn a_tile_reads_the_chunks_of_its_keys() {
        assert_eq!(tile_chunks(1, 64), 1);
        assert_eq!(tile_chunks(G4_CHUNK, 64), 1);
        assert_eq!(tile_chunks(G4_CHUNK + 1, 64), 2);
        assert_eq!(tile_chunks(64 * G4_CHUNK, 64), 64);
        // never past the cache, never none
        assert_eq!(tile_chunks(65 * G4_CHUNK, 64), 64);
        assert_eq!(tile_chunks(0, 64), 1);
        for end in [1, 255, 4095, 4096, 4097, 8192, 8193, 100_000] {
            assert_eq!(tile_chunks(end, 64), end.div_ceil(G4_CHUNK).clamp(1, 64));
        }
    }

    #[test]
    fn the_step_buckets_are_the_ladder_s_rungs() {
        assert_eq!(step_buckets(1), vec![1]);
        assert_eq!(step_buckets(8), vec![1, 2, 3, 4, 6, 8]);
        assert_eq!(step_buckets(64), vec![1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]);
    }
}
