//! The flight recorder: which offsets it may read and write, and the size of its ring.
//!
//! Host-side flight recorder (`--flight-recorder <file>`): bounds of what it reads and writes.
//!
//! The recorder maps one sync-object block of the device read-only and reads single objects of
//! it; it writes what it sees as fixed-size records into a ring inside a file-backed mapping (a
//! header, then the ring). Its decisions that can touch memory are here:
//!   - which object of a mapped block may be read, and at which byte offset (`fr_obj_offset`,
//!     `fr_obj_readable`): an object is read only when its whole word lies inside the block size
//!     the driver reported;
//!   - how many records the ring holds in its region of the file (`fr_rec_capacity`), whether the
//!     ring can be used at all (`fr_ring_usable`), the slot the n-th record goes to
//!     (`fr_rec_slot`), and the byte offset of a slot in the file (`fr_rec_offset`, with
//!     `fr_file_bytes` the size of the file the caller creates).
//! Which objects are worth reading (the runtime's pools), how often, and how a value change is
//! turned into a record are telemetry that decides nothing else; they live in Rust with tests.

/// `len` bytes starting at `off` lie inside a buffer of `size` bytes.
#[inline]
pub(crate) fn fr_span_ok(off: u64, len: u64, size: u64) -> bool {
    ((((off) <= (size))) && (((len) <= ((size).saturating_sub(off)))))
}

/// Byte offset of sync object `obj` in its block, objects being `word` bytes each.
#[inline]
pub fn fr_obj_offset(obj: u64, word: u64) -> u64 {
    (obj).checked_mul(word).expect("a number past 64 bits")
}

/// Object `obj` may be read from a mapped block of `size` bytes: its whole word lies inside.
#[inline]
pub fn fr_obj_readable(obj: u64, word: u64, size: u64) -> bool {
    fr_span_ok(fr_obj_offset(obj, word), word, size)
}

/// Records of `rec` bytes the ring holds in a region of `region` bytes (none when `rec` is 0).
#[inline]
pub fn fr_rec_capacity(region: u64, rec: u64) -> u64 {
    { let __a = region; let __b = rec; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// A ring of `cap` records can take records.
#[inline]
pub fn fr_ring_usable(cap: u64) -> bool {
    ((cap) > (0_u64))
}

/// The slot the n-th record written goes to: the ring wraps, the oldest records are overwritten.
#[inline]
pub fn fr_rec_slot(n: u64, cap: u64) -> u64 {
    { let __a = n; let __b = cap; if __b == 0_u64 { __a } else { __a % __b } }
}

/// Size of the record file: a header of `hdr` bytes, then the ring's region.
#[inline]
pub fn fr_file_bytes(hdr: u64, region: u64) -> u64 {
    (hdr).checked_add(region).expect("a number past 64 bits")
}

/// Byte offset in the file of ring slot `slot` (records of `rec` bytes after a header of `hdr`).
#[inline]
pub fn fr_rec_offset(hdr: u64, slot: u64, rec: u64) -> u64 {
    (hdr).checked_add((slot).checked_mul(rec).expect("a number past 64 bits")).expect("a number past 64 bits")
}
