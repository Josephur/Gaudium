//! Inkling 2 image input: the tile grid, the tower's sizes and the rows for the prefill.

use crate::media_canvas_ok;

/// Tiles along one axis from the quotient and remainder of the pixel count by the tile side: one
/// more tile for a remainder (the padded part of the last tile).
#[inline]
pub fn ikv_side_of(q: u64, r: u64) -> u64 {
    match r {
        0_u64 => q,
        1_u64..=u64::MAX => (1_u64).checked_add(q).expect("a number past 64 bits"),
    }
}

/// Tiles along an axis of `px` pixels with tiles of `tile` pixels: the axis rounded up to whole
/// tiles (the image is padded at its bottom / right, never resized).
#[inline]
pub fn ikv_side(px: u64, tile: u64) -> u64 {
    ikv_side_of({ let __a = px; let __b = tile; if __b == 0_u64 { 0_u64 } else { __a / __b } }, { let __a = px; let __b = tile; if __b == 0_u64 { __a } else { __a % __b } })
}

/// An image of `rows x cols` tiles (one token per tile) against a limit of `max_tokens`. The area
/// test is the overflow-free canvas test of the media check (rows <= max / cols, cols > 0).
#[inline]
pub fn ikv_tokens_fit(rows: u64, cols: u64, max_tokens: u64) -> bool {
    media_canvas_ok(cols, rows, max_tokens)
}

/// Image tokens one image may hold under a tower planned for `max_patches` patches of which
/// `ppt` make one token.
#[inline]
pub fn ikv_token_cap(max_patches: u64, ppt: u64) -> u64 {
    { let __a = max_patches; let __b = ppt; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// Bucket ladder from `b` upwards: b, 1.5 b, 2 b, 3 b, 4 b, ... (`fuel` steps at most; the
/// picks are lazy, so the ladder stops at the first rung that holds the image).
#[inline]
pub fn ikv_round_go(fuel: u64, need: u64, b: u64) -> u64 {
    match fuel {
        0_u64 => need,
        __rb_n0 @ 1_u64..=u64::MAX => { let f = __rb_n0 - 1_u64; if ((need) <= (b)) { b } else { if ((need) <= ((b).checked_add({ let __a = b; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits"))) { (b).checked_add({ let __a = b; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits") } else { ikv_round_go(f, need, (b).checked_mul(2_u64).expect("a number past 64 bits")) } } },
    }
}

#[inline]
fn ikv_round_go_or_none(fuel: u64, need: u64, b: u64) -> Option<u64> {
    Some(match fuel {
        0_u64 => need,
        __rb_n0 @ 1_u64..=u64::MAX => { let f = __rb_n0 - 1_u64; if ((need) <= (b)) { b } else { if ((need) <= ((b).checked_add({ let __a = b; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } })?)) { (b).checked_add({ let __a = b; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } })? } else { ikv_round_go_or_none(f, need, (b).checked_mul(2_u64)?)? } } },
    })
}

/// The ladder rung of an image of `need` tokens: the tower compiles one set of recipes per rung,
/// so images of nearby sizes share them (padding rows are masked out of attention). A need near the
/// top of u64 (only an operator flag can ask for one) is refused rather than doubled past it.
#[inline]
pub fn ikv_round(need: u64) -> Option<u64> {
    Some(ikv_round_go_or_none(64_u64, need, 16_u64)?)
}

/// Tokens the tower's recipes are built for when an image has `need` tokens, its ladder rung is
/// `rung` (`ikv_round(need)`) and the tower holds at most `cap`: the rung, never below the image
/// and never above the plan, whatever the ladder says.
#[inline]
pub fn ikv_bucket(need: u64, rung: u64, cap: u64) -> u64 {
    ((need).max(rung)).min(cap)
}

/// Rows of a tower sequence of `tokens` image tokens of `ppt` patches each: the class row first,
/// then the patches (refused on overflow: the plan's sizes come from operator flags).
#[inline]
pub fn ikv_seq_rows(tokens: u64, ppt: u64) -> Option<u64> {
    Some((1_u64).checked_add((tokens).checked_mul(ppt)?)?)
}

/// Whether key row `j` of a bucketed sequence takes part in attention when the image has `tokens`
/// tokens: the class row and the image's patches do, the padding rows behind them do not.
#[inline]
pub fn ikv_key_live(j: u64, tokens: u64, ppt: u64) -> bool {
    ((j) < (ikv_seq_rows(tokens, ppt).expect("a number past 64 bits")))
}

/// Columns of the feature buffer: column 0 stays zero (what text rows read), then one column per
/// image token of a request, then room for the padding columns the merger of the last image's
/// bucket writes behind its tokens (refused on overflow: both counts come from operator flags).
#[inline]
pub fn ikv_feat_cols(max_tokens: u64, cap: u64) -> Option<u64> {
    Some(((1_u64).checked_add(max_tokens)?).checked_add(cap)?)
}

/// Feature column a prompt row reads: an image row (the `rank`-th placeholder of the prompt) its
/// own column, a text row the zero column.
#[inline]
pub fn ikv_feat_row(is_img: bool, rank: u64) -> u64 {
    match is_img {
        true => (1_u64).checked_add(rank).expect("a number past 64 bits"),
        false => 0_u64,
    }
}

/// Column the first image's features start at: behind the text rows' column.
#[inline]
pub fn ikv_feat_start() -> u64 {
    1_u64
}

/// Column the next image's features start at when this image's start at `off` and it has `tokens`
/// tokens (the padding columns of its bucket behind them are overwritten by the next image).
#[inline]
pub fn ikv_feat_next(off: u64, tokens: u64) -> u64 {
    (off).checked_add(tokens).expect("a number past 64 bits")
}

/// The check the caller runs before a merger writes: inside the buffer, and starting behind the
/// column the text rows read (so a write can never cover it). Overflow-free: `off + b` is not formed.
#[inline]
pub fn ikv_feat_write_safe(off: u64, b: u64, cols: u64) -> bool {
    ((((ikv_feat_row(false, 0_u64)) < (off))) && (((((off) <= (cols))) && (((b) <= ((cols).saturating_sub(off)))))))
}

/// A request's prompt placeholders against its images' features: one row each, no more, no less.
#[inline]
pub fn ikv_rows_match(placeholders: u64, features: u64) -> bool {
    ((placeholders) == (features))
}
