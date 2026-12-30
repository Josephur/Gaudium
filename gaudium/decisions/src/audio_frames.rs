//! How many samples, feature frames and soft tokens an audio clip has.

/// The samples of a clip of `n` samples that are read: at most `cap`.
#[inline]
pub fn af_samples(n: u64, cap: u64) -> u64 {
    (n).min(cap)
}

/// The samples a resampler makes from `len` samples at `from` Hz for `to` Hz: the whole clip at the
/// new rate (len * to / from, rounded down), at most `cap`. (0 for a rate of 0.)
#[inline]
pub fn af_rate_len(len: u64, from: u64, to: u64) -> u64 {
    { let __a = (len).checked_mul(to).expect("a number past 64 bits"); let __b = from; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

#[inline]
pub fn af_resampled(len: u64, from: u64, to: u64, cap: u64) -> u64 {
    af_samples(af_rate_len(len, from, to), cap)
}

/// Frame i of a clip of `n` read samples holds only real samples: its window's last sample,
/// i * hop + w, lies inside the clip.
#[inline]
pub fn af_frame_real(i: u64, n: u64, w: u64, hop: u64) -> bool {
    ((((i).checked_mul(hop).expect("a number past 64 bits")).checked_add(w).expect("a number past 64 bits")) < (n))
}

/// Soft tokens of `f` real frames: two stride-2 stages keep frames 0, 4, 8, ...: ceil(f / 4).
#[inline]
pub fn af_tokens(f: u64) -> u64 {
    { let __a = (f).checked_add(3_u64).expect("a number past 64 bits"); let __b = 4_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}
