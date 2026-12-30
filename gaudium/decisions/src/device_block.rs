//! Which words of a mapped device block may be read or written.
//!
//! A core's data memory is mapped as one block. A word is touched only when all of it lies inside the block size that
//! the driver reported.

/// `len` bytes starting at `off` lie inside a buffer of `size` bytes.
#[inline]
pub(crate) fn fr_span_ok(off: u64, len: u64, size: u64) -> bool {
    ((((off) <= (size))) && (((len) <= ((size).saturating_sub(off)))))
}

/// Byte offset of word `obj` in its block, words being `word` bytes each.
#[inline]
pub fn fr_obj_offset(obj: u64, word: u64) -> u64 {
    (obj).checked_mul(word).expect("a number past 64 bits")
}

/// Word `obj` may be read or written from a mapped block of `size` bytes: its whole word lies inside.
#[inline]
pub fn fr_obj_readable(obj: u64, word: u64, size: u64) -> bool {
    fr_span_ok(fr_obj_offset(obj, word), word, size)
}
