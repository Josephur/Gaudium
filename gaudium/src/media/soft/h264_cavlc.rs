//! The values of a slice in the code without arithmetic (ITU-T H.264, clauses 9.1 and 9.2).

use super::h264_reader::*;

/// Codes for the number of coefficients and trailing ones (table 9-5), at four times the former plus the
/// latter, for 0..2, 2..4 and 4..8 coefficients nearby, and for chroma DC. (With more, [`token`].)
#[rustfmt::skip]
const TOKENS: [&[(u8, u16)]; 4] = [
    &[(1, 1), (0, 0), (0, 0), (0, 0), (6, 5), (2, 1), (0, 0), (0, 0), (8, 7), (6, 4), (3, 1), (0, 0), (9, 7),
    (8, 6), (7, 5), (5, 3), (10, 7), (9, 6), (8, 5), (6, 3), (11, 7), (10, 6), (9, 5), (7, 4), (13, 15), (11, 6),
    (10, 5), (8, 4), (13, 11), (13, 14), (11, 5), (9, 4), (13, 8), (13, 10), (13, 13), (10, 4), (14, 15), (14, 14),
    (13, 9), (11, 4), (14, 11), (14, 10), (14, 13), (13, 12), (15, 15), (15, 14), (14, 9), (14, 12), (15, 11),
    (15, 10), (15, 13), (14, 8), (16, 15), (15, 1), (15, 9), (15, 12), (16, 11), (16, 14), (16, 13), (15, 8),
    (16, 7), (16, 10), (16, 9), (16, 12), (16, 4), (16, 6), (16, 5), (16, 8)],
    &[(2, 3), (0, 0), (0, 0), (0, 0), (6, 11), (2, 2), (0, 0), (0, 0), (6, 7), (5, 7), (3, 3), (0, 0), (7, 7),
    (6, 10), (6, 9), (4, 5), (8, 7), (6, 6), (6, 5), (4, 4), (8, 4), (7, 6), (7, 5), (5, 6), (9, 7), (8, 6), (8, 5),
    (6, 8), (11, 15), (9, 6), (9, 5), (6, 4), (11, 11), (11, 14), (11, 13), (7, 4), (12, 15), (11, 10), (11, 9),
    (9, 4), (12, 11), (12, 14), (12, 13), (11, 12), (12, 8), (12, 10), (12, 9), (11, 8), (13, 15), (13, 14),
    (13, 13), (12, 12), (13, 11), (13, 10), (13, 9), (13, 12), (13, 7), (14, 11), (13, 6), (13, 8), (14, 9),
    (14, 8), (14, 10), (13, 1), (14, 7), (14, 6), (14, 5), (14, 4)],
    &[(4, 15), (0, 0), (0, 0), (0, 0), (6, 15), (4, 14), (0, 0), (0, 0), (6, 11), (5, 15), (4, 13), (0, 0), (6, 8),
    (5, 12), (5, 14), (4, 12), (7, 15), (5, 10), (5, 11), (4, 11), (7, 11), (5, 8), (5, 9), (4, 10), (7, 9),
    (6, 14), (6, 13), (4, 9), (7, 8), (6, 10), (6, 9), (4, 8), (8, 15), (7, 14), (7, 13), (5, 13), (8, 11), (8, 14),
    (7, 10), (6, 12), (9, 15), (8, 10), (8, 13), (7, 12), (9, 11), (9, 14), (8, 9), (8, 12), (9, 8), (9, 10),
    (9, 13), (8, 8), (10, 13), (9, 7), (9, 9), (9, 12), (10, 9), (10, 12), (10, 11), (10, 10), (10, 5), (10, 8),
    (10, 7), (10, 6), (10, 1), (10, 4), (10, 3), (10, 2)],
    &[(2, 1), (0, 0), (0, 0), (0, 0), (6, 7), (1, 1), (0, 0), (0, 0), (6, 4), (6, 6), (3, 1), (0, 0), (6, 3),
    (7, 3), (7, 2), (6, 5), (6, 2), (8, 3), (8, 2), (7, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)],
];
/// Codes for the number of zeros before the last coefficient, by the number of coefficients (tables 9-7, 9-8).
#[rustfmt::skip]
const ZEROS: [&[(u8, u16)]; 15] = [
    &[(1, 1), (3, 3), (3, 2), (4, 3), (4, 2), (5, 3), (5, 2), (6, 3), (6, 2), (7, 3), (7, 2), (8, 3), (8, 2),
    (9, 3), (9, 2), (9, 1)],
    &[(3, 7), (3, 6), (3, 5), (3, 4), (3, 3), (4, 5), (4, 4), (4, 3), (4, 2), (5, 3), (5, 2), (6, 3), (6, 2),
    (6, 1), (6, 0)],
    &[(4, 5), (3, 7), (3, 6), (3, 5), (4, 4), (4, 3), (3, 4), (3, 3), (4, 2), (5, 3), (5, 2), (6, 1), (5, 1),
    (6, 0)],
    &[(5, 3), (3, 7), (4, 5), (4, 4), (3, 6), (3, 5), (3, 4), (4, 3), (3, 3), (4, 2), (5, 2), (5, 1), (5, 0)],
    &[(4, 5), (4, 4), (4, 3), (3, 7), (3, 6), (3, 5), (3, 4), (3, 3), (4, 2), (5, 1), (4, 1), (5, 0)],
    &[(6, 1), (5, 1), (3, 7), (3, 6), (3, 5), (3, 4), (3, 3), (3, 2), (4, 1), (3, 1), (6, 0)],
    &[(6, 1), (5, 1), (3, 5), (3, 4), (3, 3), (2, 3), (3, 2), (4, 1), (3, 1), (6, 0)],
    &[(6, 1), (4, 1), (5, 1), (3, 3), (2, 3), (2, 2), (3, 2), (3, 1), (6, 0)],
    &[(6, 1), (6, 0), (4, 1), (2, 3), (2, 2), (3, 1), (2, 1), (5, 1)],
    &[(5, 1), (5, 0), (3, 1), (2, 3), (2, 2), (2, 1), (4, 1)],
    &[(4, 0), (4, 1), (3, 1), (3, 2), (1, 1), (3, 3)],
    &[(4, 0), (4, 1), (2, 1), (1, 1), (3, 1)],
    &[(3, 0), (3, 1), (1, 1), (2, 1)],
    &[(2, 0), (2, 1), (1, 1)],
    &[(1, 0), (1, 1)],
];
/// The same for chroma DC (table 9-9).
#[rustfmt::skip]
const ZEROS_DC: [&[(u8, u16)]; 3] = [
    &[(1, 1), (2, 1), (3, 1), (3, 0)],
    &[(1, 1), (2, 1), (2, 0)],
    &[(1, 1), (1, 0)],
];

/// The coded blocks by their number, intra then inter (table 9-4).
#[rustfmt::skip]
const PATTERN: [[u8; 48]; 2] = [[
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26, 28, 35, 37, 42, 44, 1,
    2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
], [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34, 36, 40, 39, 43, 45,
    46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
]];
/// The same in a grey picture.
const PATTERN_GREY: [[u8; 16]; 2] = [
    [15, 0, 7, 11, 13, 14, 3, 5, 10, 12, 1, 2, 4, 8, 6, 9],
    [0, 1, 2, 4, 8, 3, 5, 10, 12, 15, 7, 11, 13, 14, 6, 9],
];

/// How many coefficients come after more than this many zeros is told by the first set bit and the
/// three bits after it: every code of [`TOKENS`] is that short. Entry: length, coefficients, ones.
type Token = [[u8; 3]; 16 * 8];
static TOKEN: [Token; 4] = [tokens(0), tokens(1), tokens(2), tokens(3)];
const MANY: usize = 4;
const DC: usize = 3;

const fn tokens(which: usize) -> Token {
    let mut t = [[0; 3]; 16 * 8];
    let codes = TOKENS[which];
    let mut zeros = 0;
    while zeros < 16 {
        let mut after = 0;
        while after < 8 {
            // The next 20 bits that this entry stands for.
            let bits = (8 | after as u32) << (16 - zeros);
            let mut i = 0;
            while i < codes.len() {
                let (len, code) = (codes[i].0 as u32, codes[i].1 as u32);
                if len > 0 && bits >> (20 - len) == code {
                    t[8 * zeros + after] = [len as u8, (i / 4) as u8, (i % 4) as u8];
                }
                i += 1;
            }
            after += 1;
        }
        zeros += 1;
    }
    t
}

/// Length, coefficients and trailing ones of the code at the start of `bits`; zeros where there is none.
#[inline]
fn token(table: usize, bits: u32) -> [u8; 3] {
    if table == MANY {
        let v = (bits >> 26) as u8;
        return if v == 3 { [6, 0, 0] } else { [6, v / 4 + 1, v % 4] };
    }
    let zeros = bits.leading_zeros();
    if table == DC && zeros >= 7 {
        // The one code without a set bit.
        return [7, 4, 3];
    }
    // (more zeros than any code starts with)
    if zeros > 15 { [0; 3] } else { TOKEN[table][(8 * zeros + (bits << 1 << zeros >> 29)) as usize] }
}

/// The next `N` bits to a value and the length of its code; length 0 where there is no code.
const fn direct<const N: usize>(codes: &[(u8, u16)]) -> [(u8, u8); N] {
    let mut t = [(0, 0); N];
    let bits = N.trailing_zeros();
    let mut at = 0;
    while at < N {
        let mut i = 0;
        while i < codes.len() {
            let (len, code) = (codes[i].0 as u32, codes[i].1 as usize);
            if len <= bits && at >> (bits - len) == code {
                t[at] = (i as u8, len as u8);
            }
            i += 1;
        }
        at += 1;
    }
    t
}

static ZERO: [[(u8, u8); 512]; 15] = {
    let mut t = [[(0, 0); 512]; 15];
    let mut i = 0;
    while i < 15 {
        t[i] = direct(ZEROS[i]);
        i += 1;
    }
    t
};
static ZERO_DC: [[(u8, u8); 8]; 3] = [direct(ZEROS_DC[0]), direct(ZEROS_DC[1]), direct(ZEROS_DC[2])];
/// Zeros before a coefficient when at most 6 are left (table 9-10).
static RUN: [[(u8, u8); 8]; 6] = [
    direct(&[(1, 1), (1, 0)]),
    direct(&[(1, 1), (2, 1), (2, 0)]),
    direct(&[(2, 3), (2, 2), (2, 1), (2, 0)]),
    direct(&[(2, 3), (2, 2), (2, 1), (3, 1), (3, 0)]),
    direct(&[(2, 3), (2, 2), (3, 3), (3, 2), (3, 1), (3, 0)]),
    direct(&[(2, 3), (3, 0), (3, 1), (3, 3), (3, 2), (3, 5), (3, 4)]),
];

pub(super) struct Cavlc<'a> {
    data: &'a [u8],
    /// The next bit.
    at: usize,
    /// The stop bit.
    stop: usize,
    depth: u32,
    /// Macroblocks to skip; `None` before the number is read.
    run: Option<u32>,
}

impl<'a> Cavlc<'a> {
    pub fn new(data: &'a [u8], at: usize, depth: u32) -> Self {
        let stop = data.iter().rposition(|&b| b != 0).map_or(0, |last| 8 * last + 7 - data[last].trailing_zeros() as usize);
        Self { data, at, stop, depth, run: None }
    }

    /// The next 32 bits. Zeros stand in for what is past the end; [`Code::end`] tells.
    #[inline]
    fn peek(&self) -> u32 {
        let from = self.at / 8;
        let v = match self.data.get(from..from + 8) {
            Some(b) => u64::from_be_bytes(b.try_into().unwrap()),
            None => (0..8).fold(0, |v, i| v << 8 | u64::from(self.data.get(from + i).copied().unwrap_or(0))),
        };
        (v << (self.at % 8) >> 32) as u32
    }

    /// At most 32 bits.
    #[inline]
    fn bits(&mut self, n: u32) -> u32 {
        let v = if n == 0 { 0 } else { self.peek() >> (32 - n) };
        self.at += n as usize;
        v
    }

    /// An Exp-Golomb code below 2^16 - 1.
    fn number(&mut self) -> Check<u32> {
        let zeros = self.peek().leading_zeros();
        if zeros > 15 {
            return Err("a value is out of range");
        }
        Ok(self.bits(2 * zeros + 1) - 1)
    }

    fn below(&mut self, count: u32) -> Check<usize> {
        let v = self.number()?;
        if v < count { Ok(v as usize) } else { Err("a value is out of range") }
    }

    fn signed(&mut self) -> Check<i32> {
        let v = self.number()? as i32;
        Ok(if v % 2 == 1 { (v + 1) / 2 } else { -(v / 2) })
    }

    /// Clause 9.2.2.
    fn levels(&mut self, all: usize, ones: usize, to: &mut [i32; 16]) -> Check<()> {
        for t in &mut to[..ones] {
            *t = 1 - 2 * self.bits(1) as i32;
        }
        let mut suffix = u32::from(all > 10 && ones < 3);
        for (i, t) in to[..all].iter_mut().enumerate().skip(ones) {
            let prefix = self.peek().leading_zeros();
            // Far above the largest one a stream may have (11 plus the bit depth).
            if prefix > 24 {
                return Err("a coefficient is out of range");
            }
            self.at += prefix as usize + 1;
            let size = match prefix {
                14 if suffix == 0 => 4,
                0..15 => suffix,
                _ => prefix - 3,
            };
            let mut code = (prefix.min(15) << suffix) + self.bits(size);
            if prefix >= 15 && suffix == 0 {
                code += 15;
            }
            if prefix >= 16 {
                code += (1 << (prefix - 3)) - 4096;
            }
            if i == ones && ones < 3 {
                code += 2;
            }
            let size = code / 2 + 1;
            if size >= too_large(self.depth) {
                return Err("a coefficient is out of range");
            }
            *t = if code % 2 == 0 { size as i32 } else { -(size as i32) };
            suffix = suffix.max(1);
            if size > 3 << (suffix - 1) && suffix < 6 {
                suffix += 1;
            }
        }
        Ok(())
    }

    /// Zeros before a coefficient, of `left` in all.
    #[inline]
    fn zeros(&mut self, left: usize) -> Check<usize> {
        let bits = self.peek();
        let (run, len) = if left <= 6 {
            RUN[left - 1][(bits >> 29) as usize]
        } else if bits >> 29 != 0 {
            (7 - (bits >> 29) as u8, 3)
        } else {
            let zeros = bits.leading_zeros() as u8;
            (zeros + 4, zeros + 1)
        };
        if usize::from(run) > left {
            return Err("more zeros than a block has room for");
        }
        self.at += usize::from(len);
        Ok(usize::from(run))
    }
}

impl Code for Cavlc<'_> {
    const COUNTS: bool = true;

    fn skipped(&mut self, _: bool, _: usize) -> Check<bool> {
        let run = match self.run {
            Some(n) => n,
            None => self.number()?,
        };
        self.run = run.checked_sub(1);
        Ok(run > 0)
    }

    fn kind(&mut self, slice: u32, grey: bool, _: usize) -> Check<Type> {
        let inter = [5, 23, 0][slice as usize];
        let n = self.below(inter + 26)?;
        if n < inter as usize {
            return Ok(match (slice, n) {
                (1, n) => b_type(n),
                (_, 0) => Type::One { lists: 1 },
                (_, 1 | 2) => Type::Halves { rows: n == 1, lists: [1, 1] },
                _ => Type::Quarters { first: n == 4 },
            });
        }
        Ok(Type::Intra(match n - inter as usize {
            0 => Intra::Blocks,
            25 => Intra::Raw,
            n => {
                let n = n as u8 - 1;
                let pattern = 16 * (n / 4 % 3) + if n >= 12 { 15 } else { 0 };
                if grey && pattern > 15 {
                    return Err("chroma in a grey picture");
                }
                Intra::Whole { mode: n % 4, pattern }
            }
        }))
    }

    fn quarter(&mut self, b: bool) -> Check<Quarter> {
        Ok(if b { B_QUARTERS[self.below(13)?] } else { P_QUARTERS[self.below(4)?] })
    }

    fn large(&mut self, _: usize) -> Check<bool> {
        Ok(self.bits(1) == 1)
    }

    fn mode(&mut self) -> Check<Option<u8>> {
        Ok(if self.bits(1) == 1 { None } else { Some(self.bits(3) as u8) })
    }

    fn chroma_mode(&mut self, _: usize) -> Check<u8> {
        Ok(self.below(4)? as u8)
    }

    fn reference(&mut self, _: usize, count: u32) -> Check<u32> {
        if count == 2 { Ok(1 - self.bits(1)) } else { self.number() }
    }

    fn difference(&mut self, _: usize, _: u8) -> Check<i32> {
        self.signed()
    }

    fn pattern(&mut self, intra: bool, grey: bool, _: [Option<u8>; 2]) -> Check<u8> {
        let which = usize::from(!intra);
        Ok(if grey { PATTERN_GREY[which][self.below(16)?] } else { PATTERN[which][self.below(48)?] })
    }

    fn qp_step(&mut self, _: bool) -> Check<i32> {
        self.signed()
    }

    fn raw(&mut self, depth: u32, samples: &mut [i32]) -> Check<()> {
        let from = self.at.div_ceil(8);
        let to = from + samples.len() * depth as usize / 8;
        let data = self.data.get(from..to).ok_or("a slice ends early")?;
        raw_samples(data, depth, samples);
        self.at = 8 * to;
        Ok(())
    }

    fn block(&mut self, kind: usize, near: [Option<u8>; 2], _: bool, scan: &[u8], to: &mut [i32]) -> Check<u8> {
        let table = if kind == CHROMA_DC {
            DC
        } else {
            let n = match near {
                [Some(a), Some(b)] => (a + b + 1) >> 1,
                [Some(n), None] | [None, Some(n)] => n,
                [None, None] => 0,
            };
            match n {
                0 | 1 => 0,
                2 | 3 => 1,
                4..8 => 2,
                _ => MANY,
            }
        };
        let [len, all, ones] = token(table, self.peek());
        let (all, ones) = (usize::from(all), usize::from(ones));
        if len == 0 || all > LENGTH[kind] {
            return Err("more coefficients than a block has room for");
        }
        self.at += usize::from(len);
        if all == 0 {
            return Ok(0);
        }
        let mut levels = [0; 16];
        self.levels(all, ones, &mut levels)?;
        let mut left = 0;
        if all < LENGTH[kind] {
            let bits = self.peek();
            let (n, len) = if kind == CHROMA_DC { ZERO_DC[all - 1][(bits >> 29) as usize] } else { ZERO[all - 1][(bits >> 23) as usize] };
            left = usize::from(n);
            if len == 0 || all + left > LENGTH[kind] {
                return Err("more zeros than a block has room for");
            }
            self.at += usize::from(len);
        }
        let mut place = all + left;
        for (i, &v) in levels[..all].iter().enumerate() {
            place -= 1;
            to[usize::from(scan[place])] = v;
            if left > 0 && i + 1 < all {
                let run = self.zeros(left)?;
                left -= run;
                place -= run;
            }
        }
        Ok(all as u8)
    }

    fn end(&mut self) -> Check<bool> {
        if self.at > self.stop {
            return Err("a slice ends early");
        }
        // (after the last macroblock that is skipped, the data may end)
        Ok(self.at == self.stop && self.run.is_none_or(|n| n == 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No code is the start of another one, and together they fill the room there is, but for the
    /// few that table 9-5 leaves out.
    #[test]
    fn the_code_tables_are_complete() {
        let full = |t: &[(u8, u16)]| {
            let codes: Vec<_> = t.iter().filter(|c| c.0 > 0).collect();
            for a in &codes {
                assert!(codes.iter().filter(|b| b.0 >= a.0 && b.1 >> (b.0 - a.0) == a.1).count() == 1);
            }
            codes.iter().map(|c| 65536 >> c.0).sum::<u32>()
        };
        for (t, want) in TOKENS.iter().zip([65534, 65528, 65472, 65536]) {
            assert_eq!(full(t), want);
        }
        assert_eq!(full(ZEROS[0]), 65408);
        assert!(ZEROS[1..].iter().chain(&ZEROS_DC).all(|t| full(t) == 65536));
    }

    #[test]
    fn every_token_is_found() {
        for (which, codes) in TOKENS.iter().enumerate() {
            for (i, &(len, code)) in codes.iter().enumerate().filter(|(_, c)| c.0 > 0) {
                for rest in [0u32, u32::MAX >> len] {
                    let bits = u32::from(code) << (32 - u32::from(len)) | rest;
                    assert_eq!(token(which, bits), [len, i as u8 / 4, i as u8 % 4], "table {which}");
                }
            }
        }
        // Six bits: the coefficients less one, and the ones. Three ones of one coefficient mean none.
        for (bits, want) in [("000011", [0, 0]), ("000000", [1, 0]), ("000001", [1, 1]), ("000100", [2, 0]), ("111111", [16, 3])] {
            for rest in [0, u32::MAX >> 6] {
                let bits = u32::from_str_radix(bits, 2).unwrap() << 26 | rest;
                assert_eq!(token(MANY, bits), [6, want[0], want[1]]);
            }
        }
    }

    /// The example with a level of each kind: 0, 3, 0, 1, -1, -1, 0, 1, 0.
    #[test]
    fn a_block_is_put_together() {
        let bits = "0000100" .to_owned() + "011" + "1" + "0010" + "111" + "10" + "1" + "101" + "1";
        let mut bytes: Vec<u8> = Vec::new();
        for i in (0..bits.len()).step_by(8) {
            bytes.push(u8::from_str_radix(&format!("{:0<8}", &bits[i..bits.len().min(i + 8)]), 2).unwrap());
        }
        let mut c = Cavlc::new(&bytes, 0, 8);
        let mut to = [0; 16];
        let scan: [u8; 16] = std::array::from_fn(|i| i as u8);
        assert_eq!(c.block(LUMA_4X4, [None; 2], true, &scan, &mut to), Ok(5));
        assert_eq!(to[..9], [0, 3, 0, 1, -1, -1, 0, 1, 0]);
    }
}
