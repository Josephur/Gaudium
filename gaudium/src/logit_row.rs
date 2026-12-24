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
pub(crate) fn as_bytes(values: &[u16]) -> &[u8] {
    const { assert!(cfg!(target_endian = "little")) };
    // SAFETY: a u16 is two bytes without padding, which any reader may see.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// The next `n` BF16 values of `from`. The caller has checked `n`.
#[allow(unsafe_code)]
pub(crate) fn read(from: &mut impl Read, n: usize) -> io::Result<Vec<u16>> {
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
    /// The place of each block's largest entry that is not NaN.
    tops(row: &[u16]) -> Vec<i16> {
        let place = |b: u16| { let p = place(b); if p > TOP { i16::MIN } else { p } };
        row.chunks(BLOCK).map(|c| c.iter().fold(i16::MIN, |m, &b| m.max(place(b)))).collect()
    }
}

wide! {
    /// The entries at or above place `floor` that are not NaN, in the order of their ids.
    collect(row: &[u16], tops: &[i16], floor: i16) -> Near {
        let hit = |b: u16| { let p = place(b); (p >= floor) & (p <= TOP) };
        let mut near = Near::default();
        for (k, (block, _)) in row.chunks(BLOCK).zip(tops).enumerate().filter(|(_, (_, top))| **top >= floor) {
            for (j, part) in block.chunks(PART).enumerate() {
                if !part.iter().fold(false, |any, &b| any | hit(b)) {
                    continue;
                }
                let (mut at, mut n) = ([0u8; PART], 0);
                for (i, &b) in part.iter().enumerate() {
                    at[n] = i as u8;
                    n += usize::from(hit(b));
                }
                let first = (k * BLOCK + j * PART) as u32;
                near.ids.extend(at[..n].iter().map(|&i| first + u32::from(i)));
                near.logits.extend(at[..n].iter().map(|&i| bf16_to_f32(part[usize::from(i)])));
            }
        }
        near
    }
}

/// The first of the largest entries of a row of numbers, +0 above -0.
// TODO(rusty-bends-overhaul): no entry is above it, and none before it is equal.
pub(crate) fn largest(row: &[u16]) -> u32 {
    let tops = tops(row);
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
    pub(crate) fn raise(&mut self, floor: f32) {
        let mut n = 0;
        for i in 0..self.logits.len() {
            (self.ids[n], self.logits[n]) = (self.ids[i], self.logits[i]);
            n += usize::from(self.logits[i] >= floor);
        }
        self.ids.truncate(n);
        self.logits.truncate(n);
    }
}

/// A row, and where its large entries are.
pub(crate) struct Row<'a> {
    words: &'a [u16],
    tops: Vec<i16>,
}

impl<'a> Row<'a> {
    pub(crate) fn new(words: &'a [u16]) -> Self {
        Self { words, tops: tops(words) }
    }

    /// The largest entry, minus infinity when no entry is above it. A largest entry of zero has
    /// the sign of the row's first zero.
    pub(crate) fn max(&self) -> f32 {
        let top = self.tops.iter().copied().fold(BOTTOM, i16::max);
        match at_place(top) {
            0.0 => self.words.iter().find(|&&b| b & 0x7FFF == 0).map_or(0.0, |&b| bf16_to_f32(b)),
            v => v,
        }
    }

    // TODO(rusty-bends-overhaul): every entry that compares at or above `floor` is listed once, in
    // ascending order of its id, and no other entry is.
    /// The entries that are at least `floor`, a BF16 value.
    pub(crate) fn from(&self, floor: f32) -> Near {
        if floor.is_nan() {
            return Near::default();
        }
        // the two zeros compare equal
        let bits = if floor == 0.0 { 0x8000 } else { (floor.to_bits() >> 16) as u16 };
        collect(self.words, &self.tops, place(bits))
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
                let mut next = || { h = crate::sampler::fmix32(h ^ 0x51); h };
                let row = of(&(0..n).map(|_| (next() % spread) as f32 * 0.31 - 7.0).collect::<Vec<_>>());
                let top = row.iter().map(|&b| place(b)).max().unwrap();
                assert_eq!(largest(&row) as usize, row.iter().position(|&b| place(b) == top).unwrap(), "{n} {spread}");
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
                        h = crate::sampler::fmix32(h ^ i as u32);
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
