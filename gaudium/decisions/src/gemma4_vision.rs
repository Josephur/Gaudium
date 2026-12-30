//! Gemma 4 image input: resized sizes, soft tokens against the budget, and rows of the tower.

use crate::{align_up, media_canvas_ok, vis_grid_tokens};

/// Side of the resized height from the floored candidates `th0` / `tw0` (whole squares of `side`
/// pixels at the budget's scale): a height that floored to zero takes one square, a width that did
/// takes the height of the aspect ratio `qh` (source height over width) in squares, at most
/// `max_side`; both zero is no size.
#[inline]
pub fn g4v_pick_h(hz: bool, wz: bool, th0: u64, qh: u64, side: u64, max_side: u64) -> u64 {
    match hz {
        true => match wz {
        true => 0_u64,
        false => side,
    },
        false => match wz {
        true => ((qh).checked_mul(side).expect("a number past 64 bits")).min(max_side),
        false => th0,
    },
    }
}

/// The same for the width (`qw`: source width over height).
#[inline]
pub fn g4v_pick_w(hz: bool, wz: bool, tw0: u64, qw: u64, side: u64, max_side: u64) -> u64 {
    match hz {
        true => match wz {
        true => 0_u64,
        false => ((qw).checked_mul(side).expect("a number past 64 bits")).min(max_side),
    },
        false => match wz {
        true => side,
        false => tw0,
    },
    }
}

#[inline]
pub fn g4v_target_h(th0: u64, tw0: u64, qh: u64, side: u64, max_side: u64) -> u64 {
    g4v_pick_h(((th0) == (0_u64)), ((tw0) == (0_u64)), th0, qh, side, max_side)
}

#[inline]
pub fn g4v_target_w(th0: u64, tw0: u64, qw: u64, side: u64, max_side: u64) -> u64 {
    g4v_pick_w(((th0) == (0_u64)), ((tw0) == (0_u64)), tw0, qw, side, max_side)
}

/// Soft tokens of a resized image of `th x tw` pixels: the tokens of its grid of `patch`-pixel
/// patches under a `merge x merge` pooling, counted as every image of the request is counted.
#[inline]
pub fn g4v_tokens(th: u64, tw: u64, patch: u64, merge: u64) -> u64 {
    vis_grid_tokens({ let __a = th; let __b = patch; if __b == 0_u64 { 0_u64 } else { __a / __b } }, { let __a = tw; let __b = patch; if __b == 0_u64 { 0_u64 } else { __a / __b } }, merge)
}

/// Whether a resized size is taken: both sides whole squares of `patch * merge` pixels, neither
/// empty, and at most `max_soft` tokens (the overflow-free canvas test of the media check, on the
/// token grid the count uses).
#[inline]
pub fn g4v_size_ok(th: u64, tw: u64, patch: u64, merge: u64, max_soft: u64) -> bool {
    (((((({ let __a = th; let __b = (patch).checked_mul(merge).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((({ let __a = tw; let __b = (patch).checked_mul(merge).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && (media_canvas_ok({ let __a = { let __a = tw; let __b = patch; if __b == 0_u64 { 0_u64 } else { __a / __b } }; let __b = merge; if __b == 0_u64 { 0_u64 } else { __a / __b } }, { let __a = { let __a = th; let __b = patch; if __b == 0_u64 { 0_u64 } else { __a / __b } }; let __b = merge; if __b == 0_u64 { 0_u64 } else { __a / __b } }, max_soft)))
}

/// A width the family's row kernels take (`gaudium_ga_rmsnorm`, `gaudium_ga_lnorm`): whole blocks
/// of 128 channels, not empty.
#[inline]
pub fn g4v_width_ok(c: u64) -> bool {
    ((((c) > (0_u64))) && ((({ let __a = c; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))
}

/// The processor's and the position table's sizes: a patch, a pooling, a table row per axis.
#[inline]
pub fn g4v_grid_ok(patch: u64, pool: u64, npos: u64) -> bool {
    ((((patch) > (0_u64))) && (((((pool) > (0_u64))) && (((npos) > (0_u64))))))
}

/// A tower has layers and an MLP.
#[inline]
pub fn g4v_tower_ok(layers: u64, inter: u64) -> bool {
    ((((layers) > (0_u64))) && (((inter) > (0_u64))))
}

/// The input sizes of the image path, from the processor's patch and pooling sizes. Each is refused
/// on overflow: the sizes come from a checkpoint's config. The pixel side of a soft token's square:
#[inline]
pub fn g4v_token_side(patch: u64, pool: u64) -> Option<u64> {
    Some((patch).checked_mul(pool)?)
}

/// ... the patches of one soft token:
#[inline]
pub fn g4v_token_patches(pool: u64) -> Option<u64> {
    Some((pool).checked_mul(pool)?)
}

/// ... the pixels of a soft token's square:
#[inline]
pub fn g4v_token_pixels(patch: u64, pool: u64) -> Option<u64> {
    Some((g4v_token_side(patch, pool)?).checked_mul(g4v_token_side(patch, pool)?)?)
}

/// ... and the values of one input row, 3 a pixel: a patch (the tower) or a soft token's merged
/// patch (`merged`: the unified embedder).
#[inline]
pub fn g4v_row_values(merged: bool, patch: u64, pool: u64) -> Option<u64> {
    Some(match merged {
        true => (3_u64).checked_mul(g4v_token_pixels(patch, pool)?)?,
        false => (3_u64).checked_mul((patch).checked_mul(patch)?)?,
    })
}

/// A size the config may give (`has`): when it does, it is `want`.
#[inline]
pub fn g4v_given_eq(has: bool, v: u64, want: u64) -> bool {
    match has {
        true => ((v) == (want)),
        false => true,
    }
}

#[inline]
fn g4v_given_eq_or_none(has: bool, v: u64, want: u64) -> Option<bool> {
    Some(match has {
        true => ((v) == (want)),
        false => true,
    })
}

/// Whether the unified embedder's sizes agree with what its graph builds: its merged patch (`mp`,
/// when the config gives one) is the processor's `pool x pool` patches of `patch` pixels a side,
/// and its projection (`proj`, when given) keeps the embedding width `hid`. Refused on overflow:
/// the sizes come from a checkpoint's config.
#[inline]
pub fn g4v_unified_ok(has_mp: bool, mp: u64, patch: u64, pool: u64, has_proj: bool, proj: u64, hid: u64) -> Option<bool> {
    Some(((g4v_given_eq_or_none(has_mp, mp, (patch).checked_mul(pool)?)?) && (g4v_given_eq_or_none(has_proj, proj, hid)?)))
}

/// Soft tokens a pixel budget holds: one per `side x side` square.
#[inline]
pub fn g4v_soft_budget(max_pixels: u64, side: u64) -> u64 {
    { let __a = max_pixels; let __b = (side).checked_mul(side).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

#[inline]
fn g4v_soft_budget_or_none(max_pixels: u64, side: u64) -> Option<u64> {
    Some({ let __a = max_pixels; let __b = (side).checked_mul(side)?; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// Whether the host processor takes a vision config: one frame per patch, 3 channels, and a pixel
/// budget that holds at least one soft token (a square of `patch * merge` pixels a side; a zero
/// patch or pooling size holds none). Refused on overflow: the sizes come from a checkpoint's
/// config.
#[inline]
pub fn g4v_processor_ok(patch: u64, merge: u64, frames: u64, channels: u64, max_pixels: u64) -> Option<bool> {
    Some(((((((frames) == (1_u64))) && (((channels) == (3_u64))))) && (((g4v_soft_budget_or_none(max_pixels, (patch).checked_mul(merge)?)?) > (0_u64)))))
}

/// Soft tokens one image may hold: the checkpoint's own budget, lowered to the tokens of `ppt`
/// patches that the tower planned for `planned_patches` patches holds.
#[inline]
pub fn g4v_image_budget(model_tokens: u64, planned_patches: u64, ppt: u64) -> u64 {
    (model_tokens).min({ let __a = planned_patches; let __b = ppt; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// Image tokens one request may hold: the configured count, never below one image of the budget;
/// the budget when no count is configured (0).
#[inline]
pub fn g4v_request_tokens(configured: u64, budget: u64) -> u64 {
    match configured {
        0_u64 => budget,
        __rb_n0 @ 1_u64..=u64::MAX => { let c = __rb_n0 - 1_u64; ((1_u64).checked_add(c).expect("a number past 64 bits")).max(budget) },
    }
}

/// Rows of the image path's recipe for an image of the budget: its patches (the tower) or its
/// tokens (the unified embedder's one recipe of fixed rows).
#[inline]
pub fn g4v_recipe_rows(unified: bool, budget: u64, ppt: u64) -> u64 {
    match unified {
        true => budget,
        false => (budget).checked_mul(ppt).expect("a number past 64 bits"),
    }
}

/// Feature columns behind a request's tokens that a recipe may write past its image: the unified
/// recipe writes all its fixed rows, the tower exactly its image's tokens.
#[inline]
pub fn g4v_pad_cols(unified: bool, budget: u64) -> u64 {
    match unified {
        true => budget,
        false => 0_u64,
    }
}

/// Patches of the whole tokens `p` patches hold (tokens of `ppt` patches each).
#[inline]
pub fn g4v_whole_token_patches(p: u64, ppt: u64) -> u64 {
    ({ let __a = p; let __b = ppt; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(ppt).expect("a number past 64 bits")
}

/// Whether a grid of `gh x gw` (patches or merged patches) has a position-table row on each axis.
#[inline]
pub fn g4v_table_holds(gh: u64, gw: u64, npos: u64) -> bool {
    ((((gh) <= (npos))) && (((gw) <= (npos))))
}

#[inline]
pub fn g4v_arena_step() -> u64 {
    256_u64
}

/// Pooling order of a patch grid with `nbx` pooling blocks of `pool x pool` patches per row (the
/// tower's input rows): row `i` holds a patch of the block of soft token `i / pool^2`, the blocks in
/// raster order (the order of the soft tokens), at offset `i % pool^2` inside its block. The grid
/// row of that patch:
#[inline]
pub fn g4v_pool_y(i: u64, nbx: u64, pool: u64) -> u64 {
    (({ let __a = { let __a = i; let __b = (pool).checked_mul(pool).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } }; let __b = nbx; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(pool).expect("a number past 64 bits")).checked_add({ let __a = { let __a = i; let __b = (pool).checked_mul(pool).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }; let __b = pool; if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits")
}

/// ... and its grid column.
#[inline]
pub fn g4v_pool_x(i: u64, nbx: u64, pool: u64) -> u64 {
    (({ let __a = { let __a = i; let __b = (pool).checked_mul(pool).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } }; let __b = nbx; if __b == 0_u64 { __a } else { __a % __b } }).checked_mul(pool).expect("a number past 64 bits")).checked_add({ let __a = { let __a = i; let __b = (pool).checked_mul(pool).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }; let __b = pool; if __b == 0_u64 { __a } else { __a % __b } }).expect("a number past 64 bits")
}

/// The pooling GEMM's 0 / 1 weight, `h` output channels by `h pool^2` input columns: the input
/// column `c` of a soft token is channel `c % h` of its patch `c / h` (the token's `pool^2`
/// consecutive rows of the pooling order, viewed as one column of `h pool^2` values). Entry `(o, c)`
/// is one when that channel is `o`.
#[inline]
pub fn g4v_pool_w_one(o: u64, c: u64, h: u64) -> bool {
    (({ let __a = c; let __b = h; if __b == 0_u64 { __a } else { __a % __b } }) == (o))
}

/// Rows of the pooling order of `nby x nbx` whole blocks.
#[inline]
pub fn g4v_pool_count(nby: u64, nbx: u64, pool: u64) -> u64 {
    ((nby).checked_mul(nbx).expect("a number past 64 bits")).checked_mul((pool).checked_mul(pool).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// The pooling-order row of the patch at grid row `y`, column `x` (the inverse of the two above).
#[inline]
pub fn g4v_pool_row(y: u64, x: u64, nbx: u64, pool: u64) -> u64 {
    (((({ let __a = y; let __b = pool; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(nbx).expect("a number past 64 bits")).checked_add({ let __a = x; let __b = pool; if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits")).checked_mul((pool).checked_mul(pool).expect("a number past 64 bits")).expect("a number past 64 bits")).checked_add((({ let __a = y; let __b = pool; if __b == 0_u64 { __a } else { __a % __b } }).checked_mul(pool).expect("a number past 64 bits")).checked_add({ let __a = x; let __b = pool; if __b == 0_u64 { __a } else { __a % __b } }).expect("a number past 64 bits")).expect("a number past 64 bits")
}

#[inline]
pub fn g4v_rot_quarter(dh: u64) -> u64 {
    { let __a = dh; let __b = 4_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// Whether output channel `o` of rotate-half takes its partner negated (`q`: the quarter): it lies
/// in the first quarter of its half.
#[inline]
pub fn g4v_rot_neg(o: u64, q: u64) -> bool {
    (({ let __a = o; let __b = (q).checked_add(q).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }) < (q))
}

#[inline]
pub fn g4v_rot_src_go(neg: bool, o: u64, q: u64) -> u64 {
    match neg {
        true => (o).checked_add(q).expect("a number past 64 bits"),
        false => (o).saturating_sub(q),
    }
}

/// The channel rotate-half reads for output channel `o`: its partner, a quarter ahead in the first
/// quarter of a half and a quarter back in the second.
#[inline]
pub fn g4v_rot_src(o: u64, q: u64) -> u64 {
    g4v_rot_src_go(g4v_rot_neg(o, q), o, q)
}

/// Whether channel `k` of a head turns with the patch's row (the head's second half; the first
/// turns with its column).
#[inline]
pub fn g4v_rope_row_axis(k: u64, q: u64) -> bool {
    ((0_u64) < ({ let __a = k; let __b = (q).checked_add(q).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } }))
}

/// The frequency of channel `k`: its place in its quarter, the frequency table's index.
#[inline]
pub fn g4v_rope_freq(k: u64, q: u64) -> u64 {
    { let __a = { let __a = k; let __b = (q).checked_add(q).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }; let __b = q; if __b == 0_u64 { __a } else { __a % __b } }
}

/// Device bytes the arena's sub-allocation takes for one buffer of `bytes`: the buffer, and at
/// least one step, so that every buffer has an address of its own (`arena_take` asks for this).
#[inline]
pub fn g4v_take_bytes(bytes: u64) -> u64 {
    (bytes).max(g4v_arena_step())
}

#[inline]
pub fn g4v_part_bytes(bytes: u64) -> u64 {
    align_up(g4v_take_bytes(bytes), g4v_arena_step())
}

/// A plan's running total after one more buffer of `bytes`.
#[inline]
pub fn g4v_add_part(total: u64, bytes: u64) -> u64 {
    (total).checked_add(g4v_part_bytes(bytes)).expect("a number past 64 bits")
}

/// Whether `rows` consecutive prefill rows fit a sliding layer's ring of `ring` slots beside its
/// window of `w` positions: the first row's window and the last row both stay in the ring
/// (`rows + w - 1 <= ring`, written so that nothing is formed past the operands).
#[inline]
pub fn g4u_fits(ring: u64, w: u64, rows: u64) -> bool {
    match w {
        0_u64 => ((rows) <= (ring)),
        __rb_n0 @ 1_u64..=u64::MAX => { let wp = __rb_n0 - 1_u64; ((((wp) < (ring))) && (((rows) <= ((ring).saturating_sub(wp))))) },
    }
}

/// Chunks of `chunk` rows of a global layer's K / V cache that a prefill tile whose rows end at row
/// `end` reads: the chunks that hold the keys before `end` (`ceil(end / chunk)`), at least one, at
/// most the `max_chunks` the cache holds.
#[inline]
pub fn g4u_tile_chunks(end: u64, chunk: u64, max_chunks: u64) -> u64 {
    (1_u64).max(({ let __a = (end).checked_add((chunk).saturating_sub(1_u64)).expect("a number past 64 bits"); let __b = chunk; if __b == 0_u64 { 0_u64 } else { __a / __b } }).min(max_chunks))
}

/// Whether a tile's embedding stage runs the image recipe: it holds image rows (their soft tokens
/// take the place of the token embedding there).
#[inline]
pub fn g4u_embed_image(has_img: bool) -> bool {
    has_img
}

/// Whether a layer of a prefill unit runs the plain, causal layer recipe: every layer of a causal
/// unit, and the global layers of a two-way unit (the reference keeps them causal). The other
/// layers, the sliding layers of a two-way unit, run the image recipes (the later tiles' key write
/// and the softmax extended to the end of each row's block).
#[inline]
pub fn g4u_layer_plain(two_way: bool, sliding: bool) -> bool {
    (!(((two_way) && (sliding))))
}

/// Whether `--build-cache` compiles the drafter's step that verifies `t` rows and drafts `kd`
/// tokens at one chunk bucket, for widths whose widest is `kmax` (`listed`: `kd` is one of them;
/// `top`: the context's top bucket). Every verify count from 1 to the widest + 1 (a first block
/// narrowed by the request's budget, or one a narrowed step handed on), drafting a listed width or
/// none (the verify-only step of a sampled decode); at the top bucket also any draft count up to
/// the widest (a step near the end of the context, which only the top bucket reaches).
#[inline]
pub fn g4c_build_step(t: u64, kd: u64, kmax: u64, listed: bool, top: bool) -> bool {
    ((((((0_u64) < (t))) && (((t) <= ((1_u64).checked_add(kmax).expect("a number past 64 bits")))))) && (((((kd) <= (kmax))) && (((((listed) || (((kd) == (0_u64))))) || (top))))))
}

/// Whether the next tile joins a unit of `tiles` tiles: an image block runs from the unit's last
/// tile into it (`cross`), and the unit has room for one more tile of the `max_tiles` the plan
/// holds buffers for (the load checks that a unit of `max_tiles` full tiles fits the ring).
#[inline]
pub fn g4u_join(cross: bool, tiles: u64, max_tiles: u64) -> bool {
    ((cross) && (((tiles) < (max_tiles))))
}

/// Whether a tile of a unit is final when the image blocks over it end at `end` (the largest
/// end) and the unit's keys end at `u`: a two-way unit's tile once its rows attended the whole of
/// their blocks; a causal unit's tile always (its rows attend nothing after their own).
#[inline]
pub fn g4u_final(two_way: bool, end: u64, u: u64) -> bool {
    match two_way {
        true => ((end) <= (u)),
        false => true,
    }
}

/// Tiles a prefill unit holds buffers for, when its tiles have `t` rows and an image block has at
/// most `b`: the tiles a block can reach from any row of a tile, its own tile included (at least
/// one). A shorter count only makes units end sooner; the tile that starts a unit is final
/// either way or the prefill refuses (`g4u_final`).
#[inline]
pub fn g4u_unit_tiles(t: u64, b: u64) -> u64 {
    (1_u64).max({ let __a = (((t).saturating_sub(1_u64)).checked_add(b).expect("a number past 64 bits")).checked_add((t).saturating_sub(1_u64)).expect("a number past 64 bits"); let __b = t; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// Whether a unit takes the tile after its last tile (`next`, of the prompt's `n` tiles): in a size
/// whose image blocks attend both ways, an image block over the unit's last row runs past the
/// unit's rows, which end at `end` (`be`: the largest end of the blocks over that row, 0 without
/// one).
#[inline]
pub fn g4u_cross(bidir: bool, next: u64, n: u64, be: u64, end: u64) -> bool {
    ((bidir) && (((((next) < (n))) && (((end) < (be))))))
}

/// Whether a unit runs the two-way form: a size whose image blocks attend both ways, with an image
/// block over one of the unit's tiles (`be`: the largest end of the blocks over its tiles, 0
/// without one).
#[inline]
pub fn g4u_two_way(bidir: bool, be: u64) -> bool {
    ((bidir) && (((0_u64) < (be))))
}

/// Whether row `p` lies in the image block of `n` rows from row `s`.
#[inline]
pub fn g4u_in_block(s: u64, n: u64, p: u64) -> bool {
    ((((s) <= (p))) && (((p) < ((s).checked_add(n).expect("a number past 64 bits")))))
}

/// Whether the image block of `n` rows from row `s` has a row in the rows `[a, b)`.
#[inline]
pub fn g4u_overlaps(s: u64, n: u64, a: u64, b: u64) -> bool {
    ((((s) < (b))) && (((a) < ((s).checked_add(n).expect("a number past 64 bits")))))
}

/// Positions after its own that the prefill row at position `p` attends in a sliding layer: a row
/// of an image block the rest of its block (which ends before `e`), cut at `u`, the end of the keys
/// the unit has written; a text row none.
#[inline]
pub fn g4u_ext(in_block: bool, p: u64, e: u64, u: u64) -> u64 {
    match in_block {
        true => ((e).min(u)).saturating_sub((1_u64).checked_add(p).expect("a number past 64 bits")),
        false => 0_u64,
    }
}
