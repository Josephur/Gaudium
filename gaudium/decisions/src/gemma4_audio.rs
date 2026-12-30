//! Shapes and row positions of the Gemma 4 audio encoder.

/// Outputs of a stride-2 convolution with kernel 3 and one position of padding over `len` inputs:
/// ceil(len / 2) (the model's geometry: frames of stage 1, mel bins of either stage).
#[inline]
pub fn g4a_half(len: u64) -> u64 {
    { let __a = (len).checked_add(1_u64).expect("a number past 64 bits"); let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// One less than `s` (0 for 0).
#[inline]
pub(crate) fn g4a_prev(s: u64) -> u64 {
    match s {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; p },
    }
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

/// Soft tokens of the longest clip the plan takes: the request's audio budget, at most the clip
/// length the model's processor cuts at.
#[inline]
pub fn g4a_clip_cap(req: u64, cut: u64) -> u64 {
    (req).min(cut)
}

/// Soft tokens of a clip of `n` samples in frames of `spt` samples, the last zero-padded:
/// ceil(n / spt) (0 for frames of 0 samples).
#[inline]
pub fn g4a_raw_tokens(n: u64, spt: u64) -> u64 {
    { let __a = (n).checked_add(g4a_prev(spt)).expect("a number past 64 bits"); let __b = spt; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}
