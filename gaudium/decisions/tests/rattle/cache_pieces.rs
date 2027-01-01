//! `host_cache`, where bytes lie: the pieces of a tile on the card and in host memory.
use super::{alike, near, num, or_none, Reached};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_rattle::safety::cache_pieces::{self as pieces, Layout};

/// A size as a cache has it, or any.
fn size(d: &mut Dice, any: bool, most: usize) -> u64 {
    if any { num(d) } else { 1 + d.below(most) as u64 }
}

#[test]
fn pieces_lie_at_the_same_places() {
    let (mut d, mut seen) = (Dice(0x91ece), Reached::default());
    for _ in 0..60_000 {
        let any = d.below(4) == 0;
        let l = Layout { chunks: size(&mut d, any, 9), heads: size(&mut d, any, 9), tiles: size(&mut d, any, 9), tile: size(&mut d, any, 1024), row: size(&mut d, any, 4096) };
        let (caches, chunk, slot, head) = (size(&mut d, any, 9), d.below(10) as u64, d.below(10) as u64, d.below(10) as u64);
        let cache = d.below(10) as u64;
        alike(|| or_none(|| v::hc_piece_len(l.tile, l.row)), || pieces::piece_bytes(l.tile, l.row));
        let span = alike(|| or_none(|| v::hc_cache_span(l.chunks, l.heads, l.tiles, l.tile, l.row)), || pieces::cache_span(&l));
        let at = alike(|| or_none(|| v::hc_piece_dev_off(chunk, slot, head, l.heads, l.tiles, l.tile, l.row)), || pieces::device_off(chunk, slot, head, &l));
        let segment = alike(|| or_none(|| v::hc_tile_bytes(caches, l.heads, l.tile, l.row)), || pieces::segment_bytes(caches, l.heads, l.tile, l.row));
        let host = alike(|| or_none(|| v::hc_piece_host_off(cache, head, l.heads, l.tile, l.row)), || pieces::host_off(cache, caches, head, l.heads, l.tile, l.row));
        let t = near(&mut d, chunk.wrapping_mul(l.tiles).wrapping_add(slot));
        let inside = alike(
            || or_none(|| v::hc_piece_inside(t, chunk, l.chunks, slot, l.tiles, head, l.heads, cache, caches)),
            || pieces::piece_inside(t, chunk, slot, head, &l, cache, caches),
        );
        seen.answer(["a piece at its place", "no such piece", "a place past 64 bits"], inside);
        if let (Some(true), Some(at), Some(span), Some(host), Some(segment)) = (inside, at, span, host, segment) {
            assert!(at + l.tile * l.row <= span && host + l.tile * l.row <= segment, "{l:?}");
        }

        let (rows, block) = (l.tiles.wrapping_mul(l.tile).wrapping_add(u64::from(d.below(6) == 0)), [1, l.tile, 2, 0, 3][d.below(5)]);
        let bytes = near(&mut d, l.chunks.wrapping_mul(l.heads).wrapping_mul(rows).wrapping_mul(l.row));
        let fits = alike(
            || or_none(|| v::hc_layout(caches, l.chunks, rows, l.heads, l.row, l.tile, block, bytes) as u8),
            || Some(pieces::layout(caches, l.chunks, rows, l.heads, l.row, l.tile, block, bytes)).filter(|&f| f != 255),
        );
        for (what, code) in [("a cache that is copied by tiles", 0), ("a cache with nothing in it", 1), ("a tile that does not fit", 2), ("a cache of another size", 3)] {
            seen.note(what, fits == Some(code));
        }
    }
    seen.each_at_least(200);
}

#[test]
fn ranges_and_completed_tiles_agree() {
    let (mut d, mut seen) = (Dice(0xb0f), Reached::default());
    for _ in 0..80_000 {
        let (a, b) = (num(&mut d), num(&mut d));
        let end = near(&mut d, a.wrapping_add(b));
        let inside = alike(|| or_none(|| v::hc_range_inside(a, b, end)), || pieces::range_inside(a, b, end));
        seen.answer(["a range inside", "a range outside", "a range past 64 bits"], inside);
        let done = near(&mut d, a.wrapping_add(1).wrapping_mul(b));
        let copied = alike(|| or_none(|| v::hc_tile_copied(a, b, done)), || pieces::tile_copied(a, b, done));
        seen.answer(["a tile that is whole", "a tile still copied", "pieces past 64 bits"], copied);
    }
    seen.each_at_least(500);
}
