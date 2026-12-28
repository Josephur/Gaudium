//! The arithmetic decoder of H.264 (clause 9.3) and HEVC (ITU-T H.265, clause 9.3.4.3), which is the same.

/// Range of the less probable symbol (H.264, table 9-44; H.265, table 9-52).
#[rustfmt::skip]
const LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [95, 116, 137, 158], [90, 110, 130, 150], [85, 104, 123, 142], [81, 99, 117, 135],
    [77, 94, 111, 128], [73, 89, 105, 122], [69, 85, 100, 116], [66, 80, 95, 110],
    [62, 76, 90, 104], [59, 72, 86, 99], [56, 69, 81, 94], [53, 65, 77, 89],
    [51, 62, 73, 85], [48, 59, 69, 80], [46, 56, 66, 76], [43, 53, 63, 72],
    [41, 50, 59, 69], [39, 48, 56, 65], [37, 45, 54, 62], [35, 43, 51, 59],
    [33, 41, 48, 56], [32, 39, 46, 53], [30, 37, 43, 50], [29, 35, 41, 48],
    [27, 33, 39, 45], [26, 31, 37, 43], [24, 30, 35, 41], [23, 28, 33, 39],
    [22, 27, 32, 37], [21, 26, 30, 35], [20, 24, 29, 33], [19, 23, 27, 31],
    [18, 22, 26, 30], [17, 21, 25, 28], [16, 20, 23, 27], [15, 19, 22, 25],
    [14, 18, 21, 24], [14, 17, 20, 23], [13, 16, 19, 22], [12, 15, 18, 21],
    [12, 14, 17, 20], [11, 14, 16, 19], [11, 13, 15, 18], [10, 12, 15, 17],
    [10, 12, 14, 16], [9, 11, 13, 15], [9, 11, 12, 14], [8, 10, 12, 14],
    [8, 9, 11, 13], [7, 9, 11, 12], [7, 9, 10, 12], [7, 8, 10, 11],
    [6, 8, 9, 11], [6, 7, 9, 10], [6, 7, 8, 9], [2, 2, 2, 2],
];

/// State after a less probable symbol (H.264, table 9-45; H.265, table 9-53).
#[rustfmt::skip]
const AFTER_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37,
    38, 38, 63,
];

/// The first state of a context: the line `m`, `n` at the quantisation parameter of the slice.
pub(super) fn first_state(m: i32, n: i32, qp: i32) -> u8 {
    let pre = (((m * qp.clamp(0, 51)) >> 4) + n).clamp(1, 126);
    (if pre <= 63 { (63 - pre) << 1 } else { (pre - 64) << 1 | 1 }) as u8
}

/// The arithmetic decoder, with its `N` contexts.
pub(super) struct Coder<'a, const N: usize> {
    pub data: &'a [u8],
    /// The next byte that is not in `value`.
    at: usize,
    /// The offset register, with `spare` bits below it that are not used yet.
    value: u64,
    spare: u32,
    range: u32,
    /// Probability state times two, plus the more probable symbol.
    pub context: [u8; N],
}

impl<'a, const N: usize> Coder<'a, N> {
    pub fn new(data: &'a [u8], context: [u8; N]) -> Self {
        let mut c = Self { data, at: 0, value: 0, spare: 0, range: 0, context };
        c.start(0);
        c
    }

    /// Goes on at another byte. The contexts stay.
    pub fn start(&mut self, at: usize) {
        (self.at, self.value, self.range) = (at, 0, 510);
        self.take(5);
        self.spare = 40 - 9;
    }

    /// Zeros stand in for what is past the end; [`Self::inside`] tells.
    fn take(&mut self, bytes: usize) {
        for _ in 0..bytes {
            self.value = self.value << 8 | u64::from(self.data.get(self.at).copied().unwrap_or(0));
            self.at += 1;
        }
    }

    /// One symbol uses at most 7 bits.
    #[inline]
    fn fill(&mut self) {
        if self.spare < 8 {
            self.take(4);
            self.spare += 32;
        }
    }

    /// Bits used so far.
    pub fn position(&self) -> usize {
        8 * self.at - self.spare as usize
    }

    pub fn inside(&self) -> bool {
        self.position() <= 8 * self.data.len()
    }

    #[inline]
    pub fn bit(&mut self, context: usize) -> bool {
        self.fill();
        let c = &mut self.context[context];
        let (state, likely) = (usize::from(*c >> 1), *c & 1);
        let low = u32::from(LPS[state][(self.range >> 6 & 3) as usize]);
        self.range -= low;
        let limit = u64::from(self.range) << self.spare;
        if self.value < limit {
            if state < 62 {
                *c += 2;
            }
            if self.range < 256 {
                self.range <<= 1;
                self.spare -= 1;
            }
            return likely == 1;
        }
        self.value -= limit;
        *c = AFTER_LPS[state] << 1 | if state == 0 { likely ^ 1 } else { likely };
        let shift = low.leading_zeros() - 23;
        self.range = low << shift;
        self.spare -= shift;
        likely == 0
    }

    #[inline]
    pub fn bypass(&mut self) -> bool {
        self.fill();
        self.spare -= 1;
        let limit = u64::from(self.range) << self.spare;
        let v = self.value >= limit;
        if v {
            self.value -= limit;
        }
        v
    }

    /// A bit as it is, by its number from the start of the data; zero past the end.
    pub fn raw_bit(&self, at: usize) -> bool {
        self.data.get(at / 8).is_some_and(|b| b >> (7 - at % 8) & 1 == 1)
    }

    /// The symbol that ends a slice or a part of one, or announces raw samples.
    pub fn end(&mut self) -> bool {
        self.fill();
        self.range -= 2;
        if self.value >= u64::from(self.range) << self.spare {
            return true;
        }
        if self.range < 256 {
            self.range <<= 1;
            self.spare -= 1;
        }
        false
    }

    /// `n` symbols without contexts, the first one on top.
    #[inline]
    pub fn bits(&mut self, n: u32) -> u32 {
        (0..n).fold(0, |v, _| v << 1 | u32::from(self.bypass()))
    }

    /// Exp-Golomb code of order `k` without contexts, for values below 2^18.
    pub fn golomb(&mut self, mut k: u32) -> Result<u32, &'static str> {
        let mut v = 0;
        while self.bypass() {
            v += 1 << k;
            k += 1;
            if k > 17 {
                return Err("a value is out of range");
            }
        }
        Ok(v + self.bits(k))
    }
}
