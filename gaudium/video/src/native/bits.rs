//! Bit reader for parameter sets and slice headers, and Annex B unit splitting.

use crate::Colour;

/// Reads the payload of one unit with the emulation prevention bytes taken out.
pub(crate) struct Bits {
    data: Vec<u8>,
    pos: usize,
}

impl Bits {
    /// `payload` starts after the unit header. At most `most` bytes are taken: headers are short.
    pub fn new(payload: &[u8], most: usize) -> Self {
        let mut data = Vec::with_capacity(payload.len().min(most));
        let mut zeros = 0;
        for &b in payload {
            if data.len() == most {
                break;
            }
            if zeros >= 2 && b == 3 {
                zeros = 0;
                continue;
            }
            zeros = if b == 0 { zeros + 1 } else { 0 };
            data.push(b);
        }
        Self { data, pos: 0 }
    }

    /// The bytes as they are, for formats that do not guard start codes.
    pub fn plain(data: &[u8]) -> Self {
        Self { data: data.to_vec(), pos: 0 }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    // TODO(proof #1217): a read past the end is an error, never a value.
    pub fn flag(&mut self) -> Result<bool, String> {
        let b = self.data.get(self.pos / 8).ok_or("header ends early")?;
        let v = b >> (7 - self.pos % 8) & 1 == 1;
        self.pos += 1;
        Ok(v)
    }

    pub fn u(&mut self, n: u32) -> Result<u32, String> {
        debug_assert!(n <= 32);
        (0..n).try_fold(0u32, |v, _| Ok(v << 1 | u32::from(self.flag()?)))
    }

    pub fn skip(&mut self, n: u32) -> Result<(), String> {
        (0..n).try_for_each(|_| self.flag().map(|_| ()))
    }

    /// Unsigned Exp-Golomb code.
    pub fn ue(&mut self) -> Result<u32, String> {
        let mut zeros = 0;
        while !self.flag()? {
            zeros += 1;
            if zeros > 31 {
                return Err("Exp-Golomb code too long".into());
            }
        }
        Ok((1u32 << zeros) - 1 + self.u(zeros)?)
    }

    /// `ue` with an upper bound, for every value that sizes something.
    pub fn ue_max(&mut self, most: u32, what: &str) -> Result<u32, String> {
        let v = self.ue()?;
        if v > most {
            return Err(format!("{what} {v} is above {most}"));
        }
        Ok(v)
    }

    /// Signed Exp-Golomb code.
    pub fn se(&mut self) -> Result<i32, String> {
        let k = i64::from(self.ue()?);
        Ok((if k % 2 == 1 { (k + 1) / 2 } else { -(k / 2) }) as i32)
    }

    /// The start of the usability block that H.264 and HEVC share, up to the chroma position flag:
    /// what the samples mean.
    pub fn video_signal(&mut self) -> Result<Colour, String> {
        if self.flag()? && self.u(8)? == 255 {
            self.skip(32)?;
        }
        if self.flag()? {
            self.skip(1)?;
        }
        let mut c = Colour::VIDEO;
        if self.flag()? {
            self.skip(3)?;
            c.full = self.flag()?;
            if self.flag()? {
                self.skip(16)?;
                c = Colour::of_video(self.u(8)?, c.full);
            }
        }
        Ok(c)
    }

    /// `se` inside a range.
    pub fn se_in(&mut self, lo: i32, hi: i32, what: &str) -> Result<i32, String> {
        let v = self.se()?;
        if v < lo || v > hi {
            return Err(format!("{what} {v} is outside {lo}..{hi}"));
        }
        Ok(v)
    }

    /// Whether anything but the stop bit is left.
    pub fn more_data(&self) -> bool {
        let Some(last) = self.data.iter().rposition(|&b| b != 0) else { return false };
        let stop = last * 8 + 7 - self.data[last].trailing_zeros() as usize;
        self.pos < stop
    }
}

/// The units of an Annex B packet, start codes and trailing zeros taken off.
pub(crate) fn units(b: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= b.len() {
        if b[i + 2] > 1 {
            i += 3;
        } else if b[i..i + 3] == [0, 0, 1] {
            starts.push(i);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for (k, &s) in starts.iter().enumerate() {
        let mut end = starts.get(k + 1).copied().unwrap_or(b.len());
        while end > s + 3 && b[end - 1] == 0 {
            end -= 1;
        }
        if end > s + 3 {
            out.push(&b[s + 3..end]);
        }
    }
    out
}

/// Whether the first bit of a unit is set. H.264 (clause 7.4.1) and HEVC (clause 7.4.2.2) want it to be
/// 0; a 1 says that the unit is damaged, whatever the rest of it looks like. `rt/src/video/units.rt` has
/// the contract of this and of [`has_marked`].
#[cfg_attr(feature = "rattle", track_caller)]
pub(crate) fn marked_damaged(unit: &[u8]) -> bool {
    #[cfg(feature = "rattle")]
    return crate::container_rattle::unit_marked(unit, || marked_in_rust(unit));
    #[cfg(not(feature = "rattle"))]
    marked_in_rust(unit)
}

fn marked_in_rust(unit: &[u8]) -> bool {
    unit.first().is_some_and(|b| b & 0x80 != 0)
}

/// Whether any unit of an Annex B packet is [`marked_damaged`]. A unit begins behind every `0 0 1`, also
/// behind one inside what a file calls a single unit.
#[cfg_attr(feature = "rattle", track_caller)]
fn has_marked(packet: &[u8]) -> bool {
    let rust = || units(packet).into_iter().any(marked_in_rust);
    #[cfg(feature = "rattle")]
    return crate::container_rattle::packet_marked(packet, rust);
    #[cfg(not(feature = "rattle"))]
    rust()
}

/// Refuses an H.264 or HEVC packet for a core when any of its units is [`marked_damaged`]: what a core
/// does with such a unit was never tried.
// TODO(proof #1217): both decoders ask this before a core gets anything of a packet. (What it answers is
// proved of `units.rt`; the tests compare the two.)
pub(crate) fn refuse_marked(packet: &[u8]) -> Result<(), String> {
    if has_marked(packet) {
        return Err("damaged video: the first bit of a unit is set".into());
    }
    Ok(())
}

/// The payload of a whole unit without emulation prevention bytes. Refuses what no encoder writes: a
/// start code inside, or a prevention byte where none is needed.
pub(crate) fn payload(b: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(b.len());
    let (mut i, mut from) = (0, 0);
    while i + 3 <= b.len() {
        if b[i + 2] > 3 {
            i += 3;
        } else if b[i] == 0 && b[i + 1] == 0 {
            if b[i + 2] < 3 || b.get(i + 3).is_some_and(|&n| n > 3) {
                return Err("damaged video: bytes that cannot be inside a slice".into());
            }
            out.extend_from_slice(&b[from..i + 2]);
            from = i + 3;
            i += 3;
        } else {
            i += 1;
        }
    }
    out.extend_from_slice(&b[from..]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_and_emulation_bytes() {
        // 1 | 010 | 011 | 00100 | 0 0 1 0 1 0 0 0 ...
        let mut b = Bits::new(&[0b1010_0110, 0b0100_0000, 0, 0, 3, 0x80], 64);
        assert_eq!((b.ue().unwrap(), b.ue().unwrap(), b.ue().unwrap(), b.ue().unwrap()), (0, 1, 2, 3));
        b.skip(4 + 16).unwrap();
        assert!(!b.more_data());
        assert_eq!(b.u(8).unwrap(), 0x80);
        assert!(b.flag().is_err());
        let mut s = Bits::new(&[0b0100_1100, 0b1000_0101, 0x80], 8);
        assert_eq!((s.se().unwrap(), s.se().unwrap(), s.se().unwrap(), s.se().unwrap()), (1, -1, 2, -2));
        assert!(Bits::new(&[0; 8], 8).ue().is_err());
    }

    #[test]
    fn units_lose_start_codes_and_padding() {
        let b = [0, 0, 0, 1, 0x67, 1, 2, 0, 0, 0, 1, 0x68, 3, 0, 0, 1, 0x65, 0, 0];
        assert_eq!(units(&b), [&[0x67, 1, 2][..], &[0x68, 3], &[0x65]]);
        assert!(units(&[1, 2, 3]).is_empty());
    }

    /// Every kind of unit, in H.264 (the kind in the low bits) and in HEVC (above the layer): the first
    /// bit alone decides, and one such unit among good ones is enough.
    #[test]
    fn a_unit_with_its_first_bit_set_is_refused_whatever_its_kind() {
        for head in 0..=u8::MAX {
            let set = head >= 0x80;
            assert_eq!(marked_damaged(&[head, 1, 2]), set, "{head:#x}");
            for packet in [&[0, 0, 1, head, 1, 0x80][..], &[0, 0, 0, 1, 0x67, 1, 0, 0, 1, head, 1, 0, 0, 1, 0x65, 0x88]] {
                assert_eq!(refuse_marked(packet).is_err(), set, "{head:#x}");
            }
        }
        // The first bit of any other byte says nothing.
        assert!(!marked_damaged(&[]) && !marked_damaged(&[0x65, 0x88, 0xff]));
        assert_eq!(refuse_marked(&[0, 0, 1, 0x65, 0x88, 0xff]), Ok(()));
    }

    /// Whole side data before a picture in H.264 and in HEVC, then with the bit set on the second unit alone,
    /// with short and long start codes.
    #[test]
    fn side_data_before_a_picture_is_fine_and_the_second_unit_counts() {
        for (side, picture) in [(&[0x06, 5, 1, 0, 0x80][..], &[0x65, 0x88, 0x80][..]), (&[0x4e, 1, 5, 1, 0, 0x80], &[0x26, 1, 0xaf, 0x80])] {
            for start in [&[0, 0, 1][..], &[0, 0, 0, 1]] {
                let good = [start, side, start, picture].concat();
                assert_eq!(units(&good), [side, picture]);
                assert_eq!(refuse_marked(&good), Ok(()));
                let mut bad = good.clone();
                bad[2 * start.len() + side.len()] ^= 0x80;
                assert!(refuse_marked(&bad).unwrap_err().contains("first bit"));
            }
        }
    }

    /// What the Annex B border means for the mark, beside the same loop written out: no start code, one at the
    /// very end, bytes before the first, one inside what a sender took for a single unit, and every short
    /// packet. With `GAUDIUM_RATTLE=both` each packet is also asked in the other language.
    #[test]
    fn the_mark_is_what_stands_behind_a_start_code() {
        let plain = |b: &[u8]| (3..b.len()).any(|i| b[i - 3..i] == [0, 0, 1] && b[i] > 127);
        let cases: [(&[u8], bool); 9] = [
            (&[], false),
            (&[0xe5, 0xff], false),
            (&[0, 0, 1], false),
            (&[0, 0, 1, 0x80], true),
            (&[0xff, 0xff, 0, 0, 1, 0x65], false),
            (&[0, 0, 1, 0, 0, 1, 0xe5], true),
            (&[0, 0, 1, 0x65, 1, 0, 0, 1, 0xe5, 0, 0], true),
            // (a prevention byte keeps these from being a start code)
            (&[0, 0, 1, 0x65, 0, 0, 3, 1, 0xe5], false),
            (&[0, 1, 0xe5, 0, 0, 2, 0xe5], false),
        ];
        for (b, marked) in cases {
            assert_eq!((has_marked(b), plain(b)), (marked, marked), "{b:x?}");
        }
        // Every packet of up to seven of these bytes.
        let bytes = [0u8, 1, 3, 0x65, 0xe5];
        let mut marked = 0;
        for n in 0..=7 {
            for k in 0..bytes.len().pow(n) {
                let b: Vec<u8> = (0..n).map(|i| bytes[k / bytes.len().pow(i) % bytes.len()]).collect();
                assert_eq!(has_marked(&b), plain(&b), "{b:x?}");
                assert_eq!(marked_damaged(&b), b.first() == Some(&0xe5), "{b:x?}");
                marked += usize::from(plain(&b));
            }
        }
        assert_eq!(marked, 586);
    }

    /// The same answers of both languages, asked without the switch.
    #[cfg(feature = "rattle")]
    #[test]
    fn rust_and_rattle_find_the_same_marks() {
        use gaudium_rattle::video::units as rt;
        let mut dice = gaudium_both::both::Dice(1494);
        for _ in 0..20_000 {
            let n = dice.below(40);
            let b: Vec<u8> = (0..n).map(|_| [0, 0, 1, dice.next() as u8][dice.below(4)]).collect();
            assert_eq!(units(&b).into_iter().any(marked_in_rust), rt::packet_marked(&b), "{b:x?}");
            assert_eq!(marked_in_rust(&b), rt::unit_marked(&b), "{b:x?}");
        }
    }
}
