//! Gemma 4 image input: resized sizes, soft tokens against the budget, and rows of the tower.

use crate::{media_canvas_ok, vis_grid_tokens};

/// Side of the resized height from the floored candidates `th0` / `tw0` (whole squares of `side`
/// pixels at the budget's scale): a height that floored to zero takes one square, a width that did
/// takes the height of the aspect ratio `qh` (source height over width) in squares, at most
/// `max_side`; both zero is no size.
#[inline]
pub(crate) fn g4v_pick_h(hz: bool, wz: bool, th0: u64, qh: u64, side: u64, max_side: u64) -> u64 {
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
pub(crate) fn g4v_pick_w(hz: bool, wz: bool, tw0: u64, qw: u64, side: u64, max_side: u64) -> u64 {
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
