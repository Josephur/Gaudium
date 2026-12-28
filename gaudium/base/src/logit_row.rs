//! One row of BF16 logits, read in plain loops the compiler turns into wide lanes.
//!
//! A row has some 250 000 entries, and a request whose tokens the host picks has every one of its
//! rows read here: for entries that are no number, for the largest one, and for the few near it
//! that can take part in a draw.

use crate::fp8::bf16_to_f32;
use crate::wide::wide;
use std::io::{self, Read};

/// The entries whose largest value is kept.
const BLOCK: usize = 1024;
/// The entries looked at together for one that is wanted.
const PART: usize = 64;
/// The places of the two infinities. A NaN is above the one or below the other.
const TOP: i16 = 0x7F80;
const BOTTOM: i16 = !0x7F80;

/// A BF16 value's place in the order of the values, -0 right below +0.
#[inline(always)]
fn place(b: u16) -> i16 {
    (b ^ (((b as i16) >> 15) as u16 & 0x7FFF)) as i16
}

/// The BF16 value at a place.
fn at_place(p: i16) -> f32 {
    bf16_to_f32((p ^ ((p >> 15) & 0x7FFF)) as u16)
}

/// The bytes of BF16 values, as the card and the links to its workers hold them.
#[allow(unsafe_code)]
pub fn as_bytes(values: &[u16]) -> &[u8] {
    const { assert!(cfg!(target_endian = "little")) };
    // SAFETY: a u16 is two bytes without padding, which any reader may see.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// The next `n` BF16 values of `from`. The caller has checked `n`.
#[allow(unsafe_code)]
pub fn read(from: &mut impl Read, n: usize) -> io::Result<Vec<u16>> {
    let mut values = vec![0u16; n];
    // SAFETY: the buffer holds `n` values, and any two bytes are one (little-endian, as above).
    let bytes = unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), 2 * n) };
    from.read_exact(bytes)?;
    Ok(values)
}

wide! {
    /// Every entry is a number: no NaN and no infinity.
    finite(row: &[u16]) -> bool {
        row.chunks(BLOCK).all(|c| c.iter().fold(0, |m, &b| m.max((b & 0x7FFF) as i16)) < 0x7F80)
    }
}

wide! {
    /// [`finite`] of a row's bytes, as they came from the card.
    finite_bytes(row: &[u8]) -> bool {
        let (row, _) = row.as_chunks::<2>();
        row.chunks(BLOCK).all(|c| c.iter().fold(0, |m, &b| m.max((u16::from_le_bytes(b) & 0x7FFF) as i16)) < 0x7F80)
    }
}

wide! {
    /// The first entry no sampler can order: a NaN, or plus infinity.
    first_unorderable(row: &[u16]) -> Option<usize> {
        let bad = |b: u16| (b & 0x7F80 == 0x7F80) & (b != 0xFF80);
        let block = row.chunks(BLOCK).position(|c| c.iter().fold(false, |any, &b| any | bad(b)))?;
        row.iter().skip(block * BLOCK).position(|&b| bad(b)).map(|i| block * BLOCK + i)
    }
}

wide! {
    /// The place of each block's largest entry that is not NaN, or that of a NaN below all numbers.
    // (the NaNs above plus infinity go round to the other end: a test for them in the loop keeps the
    // compiler from seeing a largest value, and it then takes one entry at a time)
    // TODO(rusty-bends-overhaul): the largest `place` of a block that is at most TOP, else `i16::MIN`.
    block_tops(row: &[u16], tops: &mut [i16]) {
        const ROUND: i16 = i16::MAX - TOP;
        for (top, block) in tops.iter_mut().zip(row.chunks(BLOCK)) {
            let mut m = i16::MIN;
            for &b in block {
                m = m.max(place(b).wrapping_add(ROUND));
            }
            let p = m.wrapping_sub(ROUND);
            *top = if p > TOP { i16::MIN } else { p };
        }
    }
}

/// [`block_tops`] into `tops`, whatever it held.
fn tops_into(row: &[u16], tops: &mut Vec<i16>) {
    tops.resize(row.len().div_ceil(BLOCK), 0);
    block_tops(row, tops);
}

/// Room for the entries found in this many blocks at a time.
const ROOM: usize = 16;

wide! {
    /// The entries at or above place `floor` that are not NaN, of blocks from number `first` on, in the
    /// order of their ids: written to the front of `ids` and `logits`, which have room for all. Their
    /// number.
    // TODO(rusty-bends-overhaul): at most as many are written as the blocks have entries.
    take(blocks: &[u16], first: usize, tops: &[i16], floor: i16, ids: &mut [u32], logits: &mut [f32]) -> usize {
        let hit = |b: u16| { let p = place(b); (p >= floor) & (p <= TOP) };
        let mut n = 0;
        for (k, (block, _)) in blocks.chunks(BLOCK).zip(tops).enumerate().filter(|(_, (_, top))| **top >= floor) {
            for (j, part) in block.chunks(PART).enumerate() {
                let (mut any, mut all) = (false, true);
                for &b in part {
                    any |= hit(b);
                    all &= hit(b);
                }
                if !any {
                    continue;
                }
                let id = ((first + k) * BLOCK + j * PART) as u32;
                let (ids, logits) = (&mut ids[n..], &mut logits[n..]);
                if all {
                    for (i, to) in ids[..part.len()].iter_mut().enumerate() {
                        *to = id + i as u32;
                    }
                    for (to, &b) in logits[..part.len()].iter_mut().zip(part) {
                        *to = bf16_to_f32(b);
                    }
                    n += part.len();
                    continue;
                }
                let mut found = 0;
                for (i, &b) in part.iter().enumerate() {
                    (ids[found], logits[found]) = (id + i as u32, bf16_to_f32(b));
                    found += usize::from(hit(b));
                }
                n += found;
            }
        }
        n
    }
}

/// The entries at or above place `floor` that are not NaN, in the order of their ids, into `near`.
fn collect(row: &[u16], tops: &[i16], floor: i16, near: &mut Near) {
    let mut n = 0;
    for (k, (blocks, tops)) in row.chunks(ROOM * BLOCK).zip(tops.chunks(ROOM)).enumerate() {
        if tops.iter().all(|&top| top < floor) {
            continue;
        }
        let room = n + blocks.len();
        if near.ids.len() < room {
            near.ids.resize(room, 0);
        }
        if near.logits.len() < room {
            near.logits.resize(room, 0.0);
        }
        n += take(blocks, k * ROOM, tops, floor, &mut near.ids[n..room], &mut near.logits[n..room]);
    }
    near.ids.truncate(n);
    near.logits.truncate(n);
}

/// The first of the largest entries of a row of numbers, +0 above -0.
// TODO(rusty-bends-overhaul): no entry is above it, and none before it is equal.
pub fn largest(row: &[u16]) -> u32 {
    let mut tops = Vec::new();
    tops_into(row, &mut tops);
    let Some((block, &top)) = tops.iter().enumerate().rev().max_by_key(|e| e.1) else { return 0 };
    let at = row[block * BLOCK..].iter().position(|&b| place(b) == top);
    (block * BLOCK + at.unwrap_or(0)) as u32
}

/// Entries of a row, in the order of their ids.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Near {
    pub ids: Vec<u32>,
    pub logits: Vec<f32>,
}

impl Near {
    /// Drops the entries below `floor`.
    pub fn raise(&mut self, floor: f32) {
        self.raise_with(floor, &mut Vec::new());
    }

    /// [`Self::raise`], and the values of the dropped entries in `beside`, which holds one for each
    /// entry or none at all.
    pub fn raise_with(&mut self, floor: f32, beside: &mut Vec<f32>) {
        assert!(self.ids.len() == self.logits.len() && (beside.is_empty() || beside.len() == self.ids.len()));
        let n = keep(&mut self.ids, &mut self.logits, beside, floor);
        self.ids.truncate(n);
        self.logits.truncate(n);
        beside.truncate(n);
    }
}

wide! {
    /// Moves the entries that are at least `floor` to the front, with their values in `beside`, if it
    /// has any. Their number.
    // TODO(rusty-bends-overhaul): the kept entries keep their order, and none is dropped or doubled.
    keep(ids: &mut [u32], logits: &mut [f32], beside: &mut [f32], floor: f32) -> usize {
        let mut n = 0;
        for at in (0..logits.len()).step_by(PART) {
            let part = at..(at + PART).min(logits.len());
            let (mut any, mut all) = (false, true);
            for &l in &logits[part.clone()] {
                any |= l >= floor;
                all &= l >= floor;
            }
            if all {
                if n < at {
                    ids.copy_within(part.clone(), n);
                    logits.copy_within(part.clone(), n);
                    if !beside.is_empty() {
                        beside.copy_within(part.clone(), n);
                    }
                }
                n += part.len();
            } else if any {
                for i in part {
                    let kept = logits[i] >= floor;
                    (ids[n], logits[n]) = (ids[i], logits[i]);
                    if !beside.is_empty() {
                        beside[n] = beside[i];
                    }
                    n += usize::from(kept);
                }
            }
        }
        n
    }
}

/// A row, and where its large entries are.
pub struct Row<'a> {
    words: &'a [u16],
    tops: Vec<i16>,
}

impl<'a> Row<'a> {
    pub fn new(words: &'a [u16]) -> Self {
        Self::with(words, Vec::new())
    }

    /// [`Self::new`] with the memory of an earlier row's [`Self::into_memory`].
    pub fn with(words: &'a [u16], mut tops: Vec<i16>) -> Self {
        tops_into(words, &mut tops);
        Self { words, tops }
    }

    pub fn into_memory(self) -> Vec<i16> {
        self.tops
    }

    /// The largest entry, minus infinity when no entry is above it. A largest entry of zero has
    /// the sign of the row's first zero.
    pub fn max(&self) -> f32 {
        let top = self.tops.iter().copied().fold(BOTTOM, i16::max);
        match at_place(top) {
            0.0 => self.words.iter().find(|&&b| b & 0x7FFF == 0).map_or(0.0, |&b| bf16_to_f32(b)),
            v => v,
        }
    }

    // TODO(rusty-bends-overhaul): every entry that compares at or above `floor` is listed once, in
    // ascending order of its id, and no other entry is.
    /// The entries that are at least `floor`, a BF16 value.
    pub fn from(&self, floor: f32) -> Near {
        let mut near = Near::default();
        self.from_into(floor, &mut near);
        near
    }

    /// [`Self::from`] into `near`, whatever it held.
    pub fn from_into(&self, floor: f32, near: &mut Near) {
        if floor.is_nan() {
            near.ids.clear();
            near.logits.clear();
            return;
        }
        // the two zeros compare equal
        let bits = if floor == 0.0 { 0x8000 } else { (floor.to_bits() >> 16) as u16 };
        collect(self.words, &self.tops, place(bits), near)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_follow_the_values() {
        let numbers = (0..=u16::MAX).filter(|&b| !bf16_to_f32(b).is_nan());
        let mut by_place: Vec<u16> = numbers.collect();
        by_place.sort_by_key(|&b| place(b));
        assert!(by_place.iter().all(|&b| at_place(place(b)).to_bits() == bf16_to_f32(b).to_bits()));
        assert!(by_place.windows(2).all(|w| bf16_to_f32(w[0]).total_cmp(&bf16_to_f32(w[1])).is_lt()));
        assert_eq!((place(0x7F80), place(0xFF80)), (TOP, BOTTOM));
        assert!((0..=u16::MAX).filter(|&b| bf16_to_f32(b).is_nan()).all(|b| place(b) > TOP || place(b) < BOTTOM));
    }

    #[test]
    fn values_cross_a_link_unchanged() {
        let row: Vec<u16> = (0..=u16::MAX).collect();
        let sent = as_bytes(&row);
        assert_eq!(sent, row.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        assert_eq!(read(&mut &sent[..], row.len()).unwrap(), row);
        assert_eq!(read(&mut &sent[2..], 3).unwrap(), [1, 2, 3]);
        assert!(read(&mut &sent[..5], 3).is_err());
        assert!(read(&mut &sent[..0], 0).unwrap().is_empty() && as_bytes(&[]).is_empty());
    }

    #[test]
    fn a_row_with_an_entry_that_is_no_number_is_found_wherever_it_is() {
        for at in [0, 63, 64, 1023, 1024, 2499] {
            for (bits, first) in [(0x7FC0, Some(at)), (0xFFC0, Some(at)), (0x7F80, Some(at)), (0xFF80, None)] {
                let mut row = vec![0x4040u16; 2500];
                assert!(finite(&row) && finite_bytes(as_bytes(&row)) && first_unorderable(&row).is_none());
                row[at] = bits;
                assert!(!finite(&row) && !finite_bytes(as_bytes(&row)), "{at} {bits:x}");
                assert_eq!(first_unorderable(&row), first, "{at} {bits:x}");
            }
        }
        assert!(finite(&[]) && first_unorderable(&[]).is_none());
    }

    #[test]
    fn the_largest_entry_is_the_first_of_its_value() {
        let of = |v: &[f32]| v.iter().map(|&v| crate::fp8::f32_to_bf16_rne(v)).collect::<Vec<_>>();
        assert_eq!([largest(&[]), largest(&of(&[-3.0])), largest(&of(&[-3.0, -1.0, -1.0]))], [0, 0, 1]);
        // the two zeros are two values
        assert_eq!([largest(&of(&[-1.0, -0.0, 0.0, 0.0])), largest(&of(&[0.0, -0.0]))], [2, 0]);
        let mut h = 3u32;
        for n in [1usize, 64, 1023, 1024, 1025, 5000] {
            for spread in [3, 50, 40_000] {
                let mut next = || { h = crate::digest::fmix32(h ^ 0x51); h };
                let row = of(&(0..n).map(|_| (next() % spread) as f32 * 0.31 - 7.0).collect::<Vec<_>>());
                let top = row.iter().map(|&b| place(b)).max().unwrap();
                assert_eq!(largest(&row) as usize, row.iter().position(|&b| place(b) == top).unwrap(), "{n} {spread}");
            }
        }
    }

    #[test]
    fn a_blocks_top_is_its_largest_number_beside_every_kind_of_nan() {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let plain = |c: &[u16]| c.iter().map(|&b| place(b)).filter(|&p| p <= TOP).max().unwrap_or(i16::MIN);
        // each block alone, and each beside the NaNs above plus infinity
        let above: Vec<u16> = (0x7F81..=0x7FFF).collect();
        for part in all.chunks(BLOCK - above.len()).chain(all.chunks(1)).chain([&above[..]]) {
            for row in [part.to_vec(), [&above[..], part].concat()] {
                let mut tops = vec![7; 3];
                tops_into(&row, &mut tops);
                assert_eq!(tops, row.chunks(BLOCK).map(plain).collect::<Vec<_>>(), "{:x}", part[0]);
            }
        }
    }

    #[test]
    fn a_raised_floor_keeps_the_entries_in_order_with_what_stands_beside_them() {
        let mut h = 9u32;
        for n in [0usize, 1, 63, 64, 65, 700] {
            // from none to all of a part
            for limit in [0u32, 1, 50, 99, 100] {
                let logits: Vec<f32> = (0..n).map(|i| { h = crate::digest::fmix32(h ^ i as u32); if i / 64 % 3 == 1 { 5.0 } else if h % 100 < limit { 1.0 } else { [-1.0, f32::NAN][i % 2] } }).collect();
                let near = Near { ids: (0..n as u32).map(|i| 3 * i).collect(), logits };
                let kept: Vec<_> = (0..n).filter(|&i| near.logits[i] >= 0.5).collect();
                let (mut a, mut b, mut beside) = (near.clone(), near.clone(), (0..n).map(|i| i as f32).collect());
                a.raise(0.5);
                b.raise_with(0.5, &mut beside);
                assert_eq!(a, b);
                assert_eq!(a, Near { ids: kept.iter().map(|&i| near.ids[i]).collect(), logits: kept.iter().map(|&i| near.logits[i]).collect() });
                assert_eq!(beside, kept.iter().map(|&i| i as f32).collect::<Vec<_>>());
            }
        }
    }

    /// The largest entry and the entries from a floor on, against a plain reading of rows with
    /// every kind of value.
    #[test]
    fn the_large_entries_are_those_of_a_plain_reading() {
        let mut h = 7u32;
        for (n, spread) in [(1usize, 9), (100, 3), (1024, 40), (2500, 7), (5000, 300)] {
            for kind in 0..6 {
                let row: Vec<u16> = (0..n)
                    .map(|i| {
                        h = crate::digest::fmix32(h ^ i as u32);
                        match (kind, h % 97) {
                            (1, 0..=9) => 0x8000,
                            (1, 10..=19) => 0,
                            (1, _) => 0xBF80 + (h >> 8) as u16 % 64,
                            (2, 0..=3) => 0x7FC1,
                            (2, 4..=6) => 0xFFC1,
                            (3, 0..=80) => 0xFF80,
                            (4, 0) => 0x7F80,
                            (5, _) => 0xFF80,
                            _ => crate::fp8::f32_to_bf16_rne(((h >> 8) % spread) as f32 * 0.37 - 5.0),
                        }
                    })
                    .collect();
                let values: Vec<f32> = row.iter().map(|&b| bf16_to_f32(b)).collect();
                let r = Row::new(&row);
                let want = values.iter().fold(f32::NEG_INFINITY, |m, &v| if v > m { v } else { m });
                assert_eq!(r.max().to_bits(), want.to_bits(), "{n} {kind}");
                for floor in [f32::NEG_INFINITY, -4.0, -0.0, 0.0, want, f32::INFINITY, f32::NAN] {
                    let ids: Vec<u32> = (0..n).filter(|&i| values[i] >= floor).map(|i| i as u32).collect();
                    let mut near = r.from(floor);
                    assert_eq!(near.ids, ids, "{n} {kind} from {floor}");
                    assert!(near.ids.iter().zip(&near.logits).all(|(&i, l)| l.to_bits() == values[i as usize].to_bits()));
                    near.raise(1.0);
                    let above: Vec<u32> = ids.into_iter().filter(|&i| values[i as usize] >= 1.0).collect();
                    assert_eq!((near.ids.len(), &near.ids), (near.logits.len(), &above));
                }
            }
        }
    }
}
