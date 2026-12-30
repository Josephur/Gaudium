//! Every length, count, size and offset that the GGUF reader takes from a file.
//!
//! GGUF container bounds: every length, count, size and offset the GGUF reader takes from a file.
//!
//! The caller (`src/gguf/`) reads the bytes; every decision about whether a value read from
//! the file may be used goes through a function here:
//!   - a span of bytes lies inside the mapping (strings, scalars, arrays, tensor data);
//!   - n elements of e bytes fit in the bytes left (array bodies, entry counts, products of dims,
//!     block counts times block bytes), compared against a quotient so that nothing overflows;
//!   - a tensor's byte size from its type's block geometry;
//!   - the general.alignment value and the padding to the data section;
//!   - a tensor's place in the data section (aligned, inside);
//!   - a run of rows of a tensor, and the row partition of a bulk decode;
//!   - small limits (array nesting, tensor rank) and the shard order of a split model;
//!   - the value-head reorder of a gated DeltaNet layer, which maps a tensor's entries one-to-one
//!     onto themselves when their number is the leading entries plus the value heads.
//! The type table (block weights and block bytes per ggml type) and the value-type sizes are
//! format facts of an outside specification; they live in Rust with tests.

/// `len` bytes starting at `off` lie inside a buffer of `size` bytes.
#[inline]
pub fn gg_span_ok(off: u64, len: u64, size: u64) -> bool {
    ((((off) <= (size))) && (((len) <= ((size).saturating_sub(off)))))
}

/// `n` elements of `elem` bytes each fit in `avail` bytes (a zero element size is refused).
/// Compared against a quotient, so a huge count read from a file cannot overflow.
#[inline]
pub fn gg_count_fits(n: u64, elem: u64, avail: u64) -> bool {
    ((((elem) > (0_u64))) && (((n) <= ({ let __a = avail; let __b = elem; if __b == 0_u64 { 0_u64 } else { __a / __b } }))))
}

/// Byte offset of element `k` of an array of `elem`-byte elements (callers first check that the
/// whole array fits, so this never overflows for an index inside it).
#[inline]
pub fn gg_elem_offset(k: u64, elem: u64) -> u64 {
    (k).checked_mul(elem).expect("a number past 64 bits")
}

/// A dimension `d` may extend an element count `acc` that stays within `limit`.
#[inline]
pub fn gg_dim_ok(acc: u64, d: u64, limit: u64) -> bool {
    gg_count_fits(acc, d, limit)
}

/// The element count after dimension `d`.
#[inline]
pub fn gg_dim_step(acc: u64, d: u64) -> u64 {
    (acc).checked_mul(d).expect("a number past 64 bits")
}

/// A sum of counts (tensors over the shards of a split model); `None` past 64 bits.
#[inline]
pub fn gg_count_add(acc: u64, n: u64) -> Option<u64> {
    Some((acc).checked_add(n)?)
}

/// A row of `row_len` weights is a whole number of blocks of `bw` weights.
#[inline]
pub fn gg_blocks_ok(row_len: u64, bw: u64) -> bool {
    ((((bw) > (0_u64))) && ((({ let __a = row_len; let __b = bw; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))
}

/// Bytes of `n` weights stored in blocks of `bw` weights and `bb` bytes.
#[inline]
pub fn gg_nbytes(n: u64, bw: u64, bb: u64) -> u64 {
    ({ let __a = n; let __b = bw; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(bb).expect("a number past 64 bits")
}

/// A tensor of `n` weights in rows of `row_len` may be stored in blocks of `bw` weights and
/// `bb` bytes, its size staying within `limit`.
#[inline]
pub fn gg_nbytes_ok(row_len: u64, n: u64, bw: u64, bb: u64, limit: u64) -> bool {
    ((gg_blocks_ok(row_len, bw)) && (gg_count_fits({ let __a = n; let __b = bw; if __b == 0_u64 { 0_u64 } else { __a / __b } }, bb, limit)))
}

/// `general.alignment`: nonzero, at most `cap`, and a divisor of `cap` (with `cap` a power of
/// two, exactly the powers of two up to `cap`).
#[inline]
pub fn gg_alignment_ok(a: u64, cap: u64) -> bool {
    ((((a) > (0_u64))) && (((((a) <= (cap))) && ((({ let __a = cap; let __b = a; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))
}

/// Padding from position `x` to the next multiple of `a`.
#[inline]
pub fn gg_pad(x: u64, a: u64) -> u64 {
    { let __a = (a).saturating_sub({ let __a = x; let __b = a; if __b == 0_u64 { __a } else { __a % __b } }); let __b = a; if __b == 0_u64 { __a } else { __a % __b } }
}

/// A position plus its padding (the caller checks the span first).
#[inline]
pub fn gg_pos_add(x: u64, d: u64) -> u64 {
    (x).checked_add(d).expect("a number past 64 bits")
}

/// A tensor of `len` bytes at offset `off` of a data section of `avail` bytes with alignment `a`.
#[inline]
pub fn gg_place_ok(off: u64, len: u64, a: u64, avail: u64) -> bool {
    (((({ let __a = off; let __b = a; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (gg_span_ok(off, len, avail)))
}

/// Rows [r0, r1) of rows of `row_bytes` bytes each lie inside `nbytes` bytes.
#[inline]
pub fn gg_rows_ok(r0: u64, r1: u64, row_bytes: u64, nbytes: u64) -> bool {
    ((((r0) <= (r1))) && (gg_count_fits(r1, row_bytes, nbytes)))
}

/// Rows per part when `rows` rows are split over `parts` workers (0 parts: 0).
#[inline]
pub fn gg_part_chunk(rows: u64, parts: u64) -> u64 {
    { let __a = (rows).checked_add((parts).saturating_sub(1_u64)).expect("a number past 64 bits"); let __b = parts; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// First row of part `i` (each part covers [lo(i), lo(i + 1))), never past the end.
#[inline]
pub fn gg_part_lo(i: u64, rows: u64, chunk: u64) -> u64 {
    (rows).min((i).checked_mul(chunk).expect("a number past 64 bits"))
}

/// A count `x` read from the file stays within `max` (array nesting, tensor rank).
#[inline]
pub fn gg_limit_ok(x: u64, max: u64) -> bool {
    ((x) <= (max))
}

/// Shard `k` of a split model of `count` shards says it is shard `no`.
#[inline]
pub fn gg_shard_ok(no: u64, k: u64, count: u64) -> bool {
    ((((no) == (k))) && (((k) < (count))))
}

/// Shard `k` of a split model of `count` shards (the first shard's `split.count`) is in the set: its own
/// `split.no` is `no` and its own `split.count` is `own`.
#[inline]
pub fn gg_shard_in_set(no: u64, own: u64, k: u64, count: u64) -> bool {
    ((gg_shard_ok(no, k, count)) && (((own) == (count))))
}

/// The shards hold the tensor count the first shard declares (`split.tensors.count`).
#[inline]
pub fn gg_tensor_total_ok(declared: u64, total: u64) -> bool {
    ((declared) == (total))
}

/// A model of `count` shards (0: not split) whose shards hold `total` tensors may be used, given
/// what its first shard declares: `has_declared` says the `split.tensors.count` key is there, with
/// value `declared`. A split model's first shard must declare a count, and it must match; a model
/// that is not split declares nothing that is checked.
#[inline]
pub fn gg_split_total_ok(count: u64, has_declared: bool, declared: u64, total: u64) -> bool {
    match has_declared {
        true => ((((count) == (0_u64))) || (gg_tensor_total_ok(declared, total))),
        false => ((count) == (0_u64)),
    }
}

/// `present` shards make up a split model of `count` shards.
#[inline]
pub fn gg_split_complete(present: u64, count: u64) -> bool {
    ((((count) > (0_u64))) && (((present) == (count))))
}

/// A converter may store the value heads of a linear-attention layer tiled, (r, k), where the
/// checkpoint groups them, (k, r): `hk` key heads, `r` value heads per key head, `d` values per
/// head, after `base` leading entries that keep their place. Checkpoint index `i` reads stored
/// index base + rr * (hk * d) + k * d + dd, with i - base = k * (r * d) + rr * d + dd.
/// The value-head part: stored offset rr * (hk * d) + (k * d + dd) of checkpoint offset j.
#[inline]
pub fn gg_vhead_sum(j: u64, hk: u64, r: u64, d: u64) -> u64 {
    (({ let __a = { let __a = j; let __b = (r).checked_mul(d).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }; let __b = d; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul((hk).checked_mul(d).expect("a number past 64 bits")).expect("a number past 64 bits")).checked_add((({ let __a = j; let __b = (r).checked_mul(d).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(d).expect("a number past 64 bits")).checked_add({ let __a = { let __a = j; let __b = (r).checked_mul(d).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }; let __b = d; if __b == 0_u64 { __a } else { __a % __b } }).expect("a number past 64 bits")).expect("a number past 64 bits")
}

#[inline]
fn gg_vhead_sum_or_none(j: u64, hk: u64, r: u64, d: u64) -> Option<u64> {
    Some((({ let __a = { let __a = j; let __b = (r).checked_mul(d)?; if __b == 0_u64 { __a } else { __a % __b } }; let __b = d; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul((hk).checked_mul(d)?)?).checked_add((({ let __a = j; let __b = (r).checked_mul(d)?; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(d)?).checked_add({ let __a = { let __a = j; let __b = (r).checked_mul(d)?; if __b == 0_u64 { __a } else { __a % __b } }; let __b = d; if __b == 0_u64 { __a } else { __a % __b } })?)?)
}

#[inline]
pub fn gg_vhead_tail(j: u64, base: u64, hk: u64, r: u64, d: u64) -> u64 {
    (base).checked_add(gg_vhead_sum(j, hk, r, d)).expect("a number past 64 bits")
}

#[inline]
fn gg_vhead_tail_or_none(j: u64, base: u64, hk: u64, r: u64, d: u64) -> Option<u64> {
    Some((base).checked_add(gg_vhead_sum_or_none(j, hk, r, d)?)?)
}

#[inline]
pub fn gg_vhead_pick(i: u64, base: u64, hk: u64, r: u64, d: u64, lead: bool) -> u64 {
    match lead {
        true => i,
        false => gg_vhead_tail((i).saturating_sub(base), base, hk, r, d),
    }
}

#[inline]
fn gg_vhead_pick_or_none(i: u64, base: u64, hk: u64, r: u64, d: u64, lead: bool) -> Option<u64> {
    Some(match lead {
        true => i,
        false => gg_vhead_tail_or_none((i).saturating_sub(base), base, hk, r, d)?,
    })
}

#[inline]
pub fn gg_vhead_src(i: u64, base: u64, hk: u64, r: u64, d: u64) -> Option<u64> {
    Some(gg_vhead_pick_or_none(i, base, hk, r, d, ((i) < (base)))?)
}

/// The `base` leading entries and the value heads: the number of entries over which the reorder
/// stays in range and sends no two entries to one place (`gg_vhead_src_in_range`,
/// `gg_vhead_src_one_to_one`).
#[inline]
pub fn gg_vhead_len(base: u64, hk: u64, r: u64, d: u64) -> u64 {
    (base).checked_add((hk).checked_mul((r).checked_mul(d).expect("a number past 64 bits")).expect("a number past 64 bits")).expect("a number past 64 bits")
}

#[inline]
fn gg_vhead_len_or_none(base: u64, hk: u64, r: u64, d: u64) -> Option<u64> {
    Some((base).checked_add((hk).checked_mul((r).checked_mul(d)?)?)?)
}

/// Whether a tensor of `n` entries has that number (`gg_vhead_fits_only_len`).
#[inline]
pub fn gg_vhead_fits(n: u64, base: u64, hk: u64, r: u64, d: u64) -> Option<bool> {
    Some(((n) == (gg_vhead_len_or_none(base, hk, r, d)?)))
}
