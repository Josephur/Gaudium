//! Baseline JPEG on a decoder core: header parsing and the register image.
//!
//! The core reads the entropy-coded data itself. It wants the quantisation and Huffman tables in
//! one small block of memory and the Huffman code counts in registers.

use super::mem::Span;
use super::regs::{self, base, Regs};

/// Quantisation tables in raster order, then the values of the two AC and the two DC tables.
pub(super) const TABLE_BYTES: usize = 3 * 64 + 2 * 162 + 2 * 12;

/// Position in raster order of each coefficient of the zigzag scan (ITU-T T.81, figure 5).
pub(in crate::media) const ZIGZAG_8X8: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54,
    47, 55, 62, 63,
];

#[derive(Clone, Default)]
struct Huffman {
    counts: [u8; 16],
    values: Vec<u8>,
}

/// What the header of a JPEG that a core can decode says.
pub(super) struct Header {
    pub width: u32,
    pub height: u32,
    quant: [[u8; 64]; 3],
    dc: [Huffman; 2],
    ac: [Huffman; 2],
    /// Offset of the entropy-coded data.
    pub scan: usize,
}

fn be16(b: &[u8], at: usize) -> Result<usize, String> {
    b.get(at..at + 2).map(|v| usize::from(v[0]) << 8 | usize::from(v[1])).ok_or_else(|| "JPEG ends early".into())
}

impl Header {
    /// Reads the header. Only 4:2:0 baseline pictures without restart intervals are taken here;
    /// the software decoder does the rest.
    pub fn parse(b: &[u8]) -> Result<Self, String> {
        let mut quant: [Option<[u8; 64]>; 4] = [None; 4];
        let mut dc: [Option<Huffman>; 4] = Default::default();
        let mut ac: [Option<Huffman>; 4] = Default::default();
        let mut frame: Option<(u32, u32, [usize; 3])> = None;
        if !b.starts_with(&[0xff, 0xd8]) {
            return Err("not a JPEG".into());
        }
        let mut at = 2;
        loop {
            while b.get(at) == Some(&0xff) && b.get(at + 1) == Some(&0xff) {
                at += 1;
            }
            if b.get(at) != Some(&0xff) {
                return Err("JPEG marker missing".into());
            }
            let marker = *b.get(at + 1).ok_or("JPEG ends early")?;
            let len = be16(b, at + 2)?;
            let body = b.get(at + 4..at + 2 + len.max(2)).ok_or("JPEG ends early")?;
            at += 2 + len.max(2);
            match marker {
                0xdb => {
                    for t in body.chunks(65) {
                        if t.len() != 65 || t[0] > 3 {
                            return Err("JPEG quantisation table is not 8 bit".into());
                        }
                        let mut q = [0; 64];
                        for (k, &v) in t[1..].iter().enumerate() {
                            q[usize::from(ZIGZAG_8X8[k])] = v;
                        }
                        quant[usize::from(t[0])] = Some(q);
                    }
                }
                0xc4 => {
                    let mut t = body;
                    while t.len() >= 17 {
                        let counts: [u8; 16] = t[1..17].try_into().unwrap();
                        let n: usize = counts.iter().map(|&c| usize::from(c)).sum();
                        let (class, id) = (t[0] >> 4, usize::from(t[0] & 15));
                        let most = if class == 0 { 12 } else { 162 };
                        if class > 1 || id > 3 || n > most || t.len() < 17 + n {
                            return Err("JPEG Huffman table is malformed".into());
                        }
                        let h = Huffman { counts, values: t[17..17 + n].to_vec() };
                        if class == 0 {
                            dc[id] = Some(h);
                        } else {
                            ac[id] = Some(h);
                        }
                        t = &t[17 + n..];
                    }
                }
                0xc0 => {
                    if body.len() != 15 || body[0] != 8 || body[5] != 3 {
                        return Err("JPEG is not 8 bit with three components".into());
                    }
                    if (body[7], body[10], body[13]) != (0x22, 0x11, 0x11) {
                        return Err("JPEG is not 4:2:0".into());
                    }
                    let (h, w) = (be16(body, 1)? as u32, be16(body, 3)? as u32);
                    frame = Some((w, h, [body[8].into(), body[11].into(), body[14].into()]));
                }
                0xc1..=0xcf => return Err("JPEG is not baseline".into()),
                0xdd if be16(body, 0)? != 0 => return Err("JPEG has restart intervals".into()),
                0xda => {
                    let (width, height, q) = frame.ok_or("JPEG scan before its frame header")?;
                    if body.len() != 10 || body[0] != 3 || body[7..10] != [0, 63, 0] {
                        return Err("JPEG scan does not hold all components".into());
                    }
                    let (y, cb) = (body[2], body[4]);
                    if body[6] != cb {
                        return Err("JPEG chroma components use different Huffman tables".into());
                    }
                    let pick = |t: &[Option<Huffman>; 4], id: u8| {
                        t.get(usize::from(id)).and_then(Clone::clone).ok_or("JPEG Huffman table missing")
                    };
                    let mut tables = [[0; 64]; 3];
                    for (d, &i) in tables.iter_mut().zip(&q) {
                        *d = quant.get(i).copied().flatten().ok_or("JPEG quantisation table missing")?;
                    }
                    return Ok(Self {
                        width,
                        height,
                        quant: tables,
                        dc: [pick(&dc, y >> 4)?, pick(&dc, cb >> 4)?],
                        ac: [pick(&ac, y & 15)?, pick(&ac, cb & 15)?],
                        scan: at,
                    });
                }
                _ => {}
            }
        }
    }

    /// The table block, in the byte order the core reads: big-endian within each 32-bit word.
    pub fn tables(&self) -> Vec<u8> {
        let mut t = Vec::with_capacity(TABLE_BYTES);
        t.extend(self.quant.iter().flatten());
        for (tables, room) in [(&self.ac, 162), (&self.dc, 12)] {
            for h in tables {
                t.extend(&h.values);
                t.resize(t.len() + room - h.values.len(), 0);
            }
        }
        swap_words(&mut t);
        t
    }

    /// The register image. `stream` starts with the entropy-coded data; the coded size rounds up
    /// to whole 16x16 units.
    pub fn regs(&self, stream: Span, tables: Span) -> Regs {
        let mut r = Regs::new();
        regs::common(&mut r);
        r.set(regs::TAB_SWAP, 3);
        r.set(regs::DEC_MODE, 3);
        r.flag(regs::FILTERING_DIS, true);
        r.flag(regs::DEC_OUT_DIS, true);
        r.set(regs::WIDTH_IN_CBS, self.width.div_ceil(16) * 2);
        r.set(regs::HEIGHT_IN_CBS, self.height.div_ceil(16) * 2);
        // Chroma uses the second Huffman tables, the whole stream is in memory, 4:2:0, one
        // quantisation table per component.
        r.word(5, 0x1a7c);
        r.word(regs::STREAM_LEN, stream.len() as u32);
        r.word(7, 63);
        let a0 = self.ac[0].counts.map(u32::from);
        let a1 = self.ac[1].counts.map(u32::from);
        let low = |a: &[u32; 16]| a[0] | a[1] << 3 | a[2] << 7 | a[3] << 11;
        let four = |a: &[u32]| a[0] | a[1] << 8 | a[2] << 16 | a[3] << 24;
        r.word(16, low(&a0) | a0[4] << 16 | a0[5] << 24);
        r.word(17, four(&a0[6..]));
        r.word(18, four(&a0[10..]));
        r.word(19, a0[14] | a0[15] << 8 | low(&a1) << 16);
        r.word(20, four(&a1[4..]));
        r.word(21, four(&a1[8..]));
        r.word(22, four(&a1[12..]));
        for (k, d) in self.dc.iter().enumerate() {
            for half in 0..2 {
                let w = (0..8).fold(0, |w, i| w | u32::from(d.counts[8 * half + i]) << (4 * i));
                r.word(23 + 2 * k + half, w);
            }
        }
        r.addr(base::STREAM, stream);
        r.word(regs::STREAM_BUF_LEN, stream.len() as u32);
        r.addr(base::TABLES, tables);
        r
    }
}

/// Reverses the bytes of each 32-bit word, padding the last one with zeros.
pub(super) fn swap_words(b: &mut Vec<u8>) {
    b.resize(b.len().next_multiple_of(4), 0);
    b.chunks_exact_mut(4).for_each(<[u8]>::reverse);
}
