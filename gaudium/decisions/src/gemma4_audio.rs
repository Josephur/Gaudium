//! Shapes and row positions of the Gemma 4 audio encoder.

use crate::{ikv_feat_cols, ikv_feat_next, ikv_feat_start};

/// Outputs of a stride-2 convolution with kernel 3 and one position of padding over `len` inputs:
/// ceil(len / 2) (the model's geometry: frames of stage 1, mel bins of either stage).
#[inline]
pub fn g4a_half(len: u64) -> u64 {
    { let __a = (len).checked_add(1_u64).expect("a number past 64 bits"); let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// One less than `s` (0 for 0).
#[inline]
pub fn g4a_prev(s: u64) -> u64 {
    match s {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; p },
    }
}

#[inline]
fn g4a_prev_or_none(s: u64) -> Option<u64> {
    Some(match s {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; p },
    })
}

/// The input position plus one that tap `k` of output `o` reads (0 is the padding before the axis).
#[inline]
pub fn g4a_tap(o: u64, k: u64) -> u64 {
    ((o).checked_mul(2_u64).expect("a number past 64 bits")).checked_add(k).expect("a number past 64 bits")
}

/// Whether shifted position `s` lies inside an axis of `len` positions: 1 <= s <= len.
#[inline]
pub fn g4a_in_range(s: u64, len: u64) -> bool {
    ((((0_u64) < (s))) && (((s) <= (len))))
}

/// Whether tap `k` of output `o` reads a position inside an axis of `len` positions (else it reads
/// zero, as the convolution's padding and the frames after the clip are).
#[inline]
pub fn g4a_tap_in(o: u64, k: u64, len: u64) -> bool {
    g4a_in_range(g4a_tap(o, k), len)
}

/// Rows of stage 1's output that a recipe of `rows` soft tokens holds for its positions: 2 rows
/// stage-1 frames of `f0n` bins each. The zero row the gather reads outside the clip is the row
/// behind them (this index); the buffer holds one more row.
#[inline]
pub fn g4a_zero_row(rows: u64, f0n: u64) -> u64 {
    ((rows).checked_mul(2_u64).expect("a number past 64 bits")).checked_mul(f0n).expect("a number past 64 bits")
}

/// Whether a clip of `t0v` stage-1 frames fits a recipe of `rows` soft tokens (2 rows stage-1
/// frames).
#[inline]
pub fn g4a_clip_ok(t0v: u64, rows: u64) -> bool {
    ((t0v) <= ((rows).checked_mul(2_u64).expect("a number past 64 bits")))
}

/// The row of stage 1's output (and of the host's tap rows) that holds position (t0, f0): rows in
/// time order, `f0n` bins each.
#[inline]
pub fn g4a_s1_row(t0: u64, f0: u64, f0n: u64) -> u64 {
    ((t0).checked_mul(f0n).expect("a number past 64 bits")).checked_add(f0).expect("a number past 64 bits")
}

/// Positions of stage 2 in a recipe of `rows` soft tokens, `f1n` bins each: the rows of the gather
/// table (row g4a_s1_row(t1, f1, f1n) for position (t1, f1)) and of stage 2's output.
#[inline]
pub fn g4a_s2_positions(rows: u64, f1n: u64) -> u64 {
    (rows).checked_mul(f1n).expect("a number past 64 bits")
}

/// Values of stage 1's tap table: `k` taps for every stage-1 row and for the zero row behind them
/// (index `zero`). Tap c of row r is value g4a_s1_row(r, c, k).
#[inline]
pub fn g4a_tap_vals(zero: u64, k: u64) -> u64 {
    g4a_s2_positions((1_u64).checked_add(zero).expect("a number past 64 bits"), k)
}

/// The stage-1 row of an in-clip neighbour: (2 t1 + a - 1) f0n + (2 f1 + b - 1).
#[inline]
pub fn g4a_nb_real(t1: u64, f1: u64, a: u64, b: u64, f0n: u64) -> u64 {
    g4a_s1_row(g4a_prev(g4a_tap(t1, a)), g4a_prev(g4a_tap(f1, b)), f0n)
}

#[inline]
pub fn g4a_nb_pick(it: bool, ib: bool, real: u64, zero: u64) -> u64 {
    match it {
        true => match ib {
        true => real,
        false => zero,
    },
        false => zero,
    }
}

/// The stage-1 row that stage-2 position (t1, f1) gathers as its neighbour (a, b) (taps 0..2 of
/// time and mel bin) in a clip of `t0v` stage-1 frames of `f0n` bins: the neighbour's own row when
/// it lies inside the clip, else the zero row `zero`.
#[inline]
pub fn g4a_nb_row(t1: u64, f1: u64, a: u64, b: u64, t0v: u64, f0n: u64, zero: u64) -> u64 {
    g4a_nb_pick(g4a_tap_in(t1, a, t0v), g4a_tap_in(f1, b, f0n), g4a_nb_real(t1, f1, a, b, f0n), zero)
}

/// `n` rounded up to a whole number of buckets of `b` (0 for a bucket of 0).
#[inline]
pub fn g4a_round_up(n: u64, b: u64) -> u64 {
    ({ let __a = (n).checked_add(g4a_prev(b)).expect("a number past 64 bits"); let __b = b; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(b).expect("a number past 64 bits")
}

#[inline]
fn g4a_round_up_or_none(n: u64, b: u64) -> Option<u64> {
    Some(({ let __a = (n).checked_add(g4a_prev_or_none(b)?)?; let __b = b; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(b)?)
}

/// Soft tokens of the recipes a clip of `n` tokens runs in: its count rounded up to the bucket `b`,
/// at most `max` (the largest recipe the plan holds). Refused on overflow (the counts come from
/// flags and the model's processor configuration).
#[inline]
pub fn g4a_recipe_rows(n: u64, b: u64, max: u64) -> Option<u64> {
    Some((g4a_round_up_or_none(n, b)?).min(max))
}

/// Feature columns behind a clip's tokens that its recipe may write: less than one bucket.
#[inline]
pub fn g4a_pad_cols(b: u64) -> u64 {
    g4a_prev(b)
}

/// Feature column a clip's encoder writes its first row to, behind the `before` soft tokens of the
/// prompt's earlier images and clips.
#[inline]
pub fn g4a_write_col(before: u64) -> u64 {
    ikv_feat_next(ikv_feat_start(), before)
}

/// Soft tokens of the longest clip the plan takes: the request's audio budget, at most the clip
/// length the model's processor cuts at.
#[inline]
pub fn g4a_clip_cap(req: u64, cut: u64) -> u64 {
    (req).min(cut)
}

/// Columns of the feature buffer of a request with images and clips: column 0 (what text rows read),
/// a column for each of `img` image and `aud` audio soft tokens, then room for the padding columns
/// the last recipe writes behind its tokens (`ip` an image's, `ap` a clip's). Refused on overflow:
/// every count comes from operator flags.
#[inline]
pub fn g4a_feat_cols(img: u64, aud: u64, ip: u64, ap: u64) -> Option<u64> {
    Some(ikv_feat_cols((img).checked_add(aud)?, (ip).max(ap))?)
}

/// Soft tokens of a clip of `n` samples in frames of `spt` samples, the last zero-padded:
/// ceil(n / spt) (0 for frames of 0 samples).
#[inline]
pub fn g4a_raw_tokens(n: u64, spt: u64) -> u64 {
    { let __a = (n).checked_add(g4a_prev(spt)).expect("a number past 64 bits"); let __b = spt; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// Rows of the clip that the raw recipe's piece starting at clip row `at` holds: the clip's rows left
/// from `at`, at most the recipe's `r` rows (the rest of the piece is zero).
#[inline]
pub fn g4a_piece_have(t: u64, at: u64, r: u64) -> u64 {
    ((t).saturating_sub(at)).min(r)
}

/// Clip row the raw recipe's k-th piece of `r` rows starts at.
#[inline]
pub fn g4a_piece_at(k: u64, r: u64) -> u64 {
    (k).checked_mul(r).expect("a number past 64 bits")
}
