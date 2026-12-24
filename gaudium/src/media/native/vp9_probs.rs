//! The probabilities of a VP9 stream: how a frame changes them with its compressed header
//! (clause 6.3 of the VP9 bitstream specification), and how the symbols that were counted while it
//! was decoded change them for the frames after it (clause 8.4).

/// Coefficient contexts: transform size, luma or chroma, intra or inter, band, neighbours.
pub(super) type PerCoef<T> = [[[[[T; 6]; 6]; 2]; 2]; 4];

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Probs {
    pub partition: [[u8; 3]; 16],
    pub y_mode: [[u8; 9]; 4],
    pub uv_mode: [[u8; 9]; 10],
    pub skip: [u8; 3],
    pub is_inter: [u8; 4],
    pub comp_mode: [u8; 5],
    pub comp_ref: [u8; 5],
    pub single_ref: [[u8; 2]; 5],
    pub mv_sign: [u8; 2],
    pub mv_bits: [[u8; 10]; 2],
    pub mv_class0_bit: [u8; 2],
    /// By the largest size that is allowed.
    pub tx: [[[u8; 3]; 2]; 4],
    pub inter_mode: [[u8; 3]; 7],
    pub interp_filter: [[u8; 2]; 4],
    pub mv_joint: [u8; 3],
    pub mv_class: [[u8; 10]; 2],
    pub mv_class0_fr: [[[u8; 3]; 2]; 2],
    pub mv_class0_hp: [u8; 2],
    pub mv_fr: [[u8; 3]; 2],
    pub mv_hp: [u8; 2],
    pub coef: PerCoef<[u8; 3]>,
}

/// How often each symbol came up in one frame.
#[derive(Clone, Default)]
pub(super) struct Counts {
    pub partition: [[u32; 4]; 16],
    pub y_mode: [[u32; 10]; 4],
    pub uv_mode: [[u32; 10]; 10],
    pub skip: [[u32; 2]; 3],
    pub is_inter: [[u32; 2]; 4],
    pub comp_mode: [[u32; 2]; 5],
    pub comp_ref: [[u32; 2]; 5],
    pub single_ref: [[[u32; 2]; 2]; 5],
    pub mv_sign: [[u32; 2]; 2],
    pub mv_bits: [[[u32; 2]; 10]; 2],
    pub mv_class0_bit: [[u32; 2]; 2],
    pub tx: [[[u32; 4]; 2]; 4],
    /// For each step of the choice, how often it went either way.
    pub inter_mode: [[[u32; 2]; 3]; 7],
    pub interp_filter: [[u32; 3]; 4],
    pub mv_joint: [u32; 4],
    pub mv_class: [[u32; 11]; 2],
    pub mv_class0_fr: [[[u32; 4]; 2]; 2],
    pub mv_class0_hp: [[u32; 2]; 2],
    pub mv_fr: [[u32; 4]; 2],
    pub mv_hp: [[u32; 2]; 2],
    /// Zero, one, more than one.
    pub token: PerCoef<[u32; 3]>,
    /// No more coefficients, or more.
    pub more: PerCoef<[u32; 2]>,
}

/// Arithmetic decoder (clause 9.2).
pub(super) struct Bools<'a> {
    data: &'a [u8],
    /// The next bit to take.
    pos: usize,
    value: u32,
    range: u32,
}

impl<'a> Bools<'a> {
    pub fn new(data: &'a [u8]) -> Result<Self, String> {
        let first = *data.first().ok_or("a VP9 frame without its compressed header")?;
        let mut b = Self { data, pos: 8, value: u32::from(first), range: 255 };
        if b.bit() {
            return Err("the compressed header of a VP9 frame is damaged".into());
        }
        Ok(b)
    }

    /// Past the end of the data come zeros, as the specification has it.
    // TODO(rusty-bends-overhaul): the value stays below the range, and the range in 128..=255.
    fn bool(&mut self, p: u8) -> bool {
        let split = 1 + ((self.range - 1) * u32::from(p) >> 8);
        let one = self.value >= split;
        if one {
            self.range -= split;
            self.value -= split;
        } else {
            self.range = split;
        }
        while self.range < 128 {
            let next = self.data.get(self.pos / 8).map_or(0, |b| b >> (7 - self.pos % 8) & 1);
            self.pos += 1;
            self.range *= 2;
            self.value = self.value * 2 + u32::from(next);
        }
        one
    }

    fn bit(&mut self) -> bool {
        self.bool(128)
    }

    fn literal(&mut self, n: u32) -> u32 {
        (0..n).fold(0, |v, _| v << 1 | u32::from(self.bit()))
    }

    /// A probability that the header may move by a coded step.
    fn update(&mut self, p: &mut u8) -> Result<(), String> {
        if !self.bool(252) {
            return Ok(());
        }
        let step = if !self.bit() {
            self.literal(4)
        } else if !self.bit() {
            self.literal(4) + 16
        } else if !self.bit() {
            self.literal(5) + 32
        } else {
            match self.literal(7) {
                v @ 0..=64 => v + 64,
                v => (v << 1) - 1 + u32::from(self.bit()),
            }
        };
        *p = moved(step, *p).ok_or("a VP9 frame changes a probability by too much")?;
        Ok(())
    }

    fn update_all<'p>(&mut self, to: impl IntoIterator<Item = &'p mut u8>) -> Result<(), String> {
        to.into_iter().try_for_each(|p| self.update(p))
    }

    /// Motion vector probabilities are sent whole.
    fn replace_all<'p>(&mut self, to: impl IntoIterator<Item = &'p mut u8>) {
        for p in to {
            if self.bool(252) {
                *p = (self.literal(7) << 1 | 1) as u8;
            }
        }
    }
}

/// The distance that a coded step stands for: every thirteenth one has a short code.
fn distance(step: u32) -> Option<u32> {
    match step {
        0..=19 => Some(7 + 13 * step),
        // The others in order, without those above.
        20..=253 => Some((step - 20) + (step - 20 + 6) / 12 + 1),
        254 => Some(253),
        _ => None,
    }
}

/// The probability that `step` turns `p` into (clauses 6.3.5 and 6.3.6).
// TODO(rusty-bends-overhaul): the result is never zero.
fn moved(step: u32, p: u8) -> Option<u8> {
    let v = distance(step)?;
    let near = |m: u32| match v {
        v if v > 2 * m => v,
        v if v & 1 == 1 => m - (v + 1) / 2,
        v => m + v / 2,
    };
    let m = u32::from(p.max(1)) - 1;
    let p = if 2 * m <= 255 { 1 + near(m) } else { 255 - near(254 - m) };
    u8::try_from(p).ok().filter(|p| *p != 0)
}

/// What the compressed header needs to know from the other one.
#[derive(Clone, Copy)]
pub(super) struct Kind {
    pub lossless: bool,
    pub intra: bool,
    pub switchable_filter: bool,
    pub high_precision: bool,
    /// Whether the references lie on both sides, so that a block may use two of them.
    pub both_sides: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Modes {
    /// 4x4 only, up to 8x8, 16x16 or 32x32, or chosen for each block (4).
    pub tx: u32,
    /// One reference, two, or chosen for each block (2).
    pub reference: u32,
}

/// Reads the compressed header and changes `p` as it says.
pub(super) fn read(data: &[u8], k: Kind, p: &mut Probs) -> Result<Modes, String> {
    let mut b = Bools::new(data)?;
    let mut tx = 0;
    if !k.lossless {
        tx = b.literal(2);
        if tx == 3 {
            tx += b.literal(1);
        }
    }
    if tx == 4 {
        for size in 1..4 {
            b.update_all(p.tx[size].iter_mut().flat_map(|c| &mut c[..size]))?;
        }
    }
    for size in p.coef.iter_mut().take(tx.min(3) as usize + 1) {
        if b.bit() {
            for (band, contexts) in size.iter_mut().flatten().flat_map(|bands| bands.iter_mut().enumerate()) {
                let used = if band == 0 { 3 } else { 6 };
                b.update_all(contexts[..used].iter_mut().flatten())?;
            }
        }
    }
    b.update_all(&mut p.skip)?;
    let mut reference = 0;
    if !k.intra {
        b.update_all(p.inter_mode.iter_mut().flatten())?;
        if k.switchable_filter {
            b.update_all(p.interp_filter.iter_mut().flatten())?;
        }
        b.update_all(&mut p.is_inter)?;
        if k.both_sides && b.bit() {
            reference = 1 + b.literal(1);
        }
        if reference == 2 {
            b.update_all(&mut p.comp_mode)?;
        }
        if reference != 1 {
            b.update_all(p.single_ref.iter_mut().flatten())?;
        }
        if reference != 0 {
            b.update_all(&mut p.comp_ref)?;
        }
        b.update_all(p.y_mode.iter_mut().flatten())?;
        b.update_all(p.partition.iter_mut().flatten())?;
        b.replace_all(&mut p.mv_joint);
        for i in 0..2 {
            b.replace_all([&mut p.mv_sign[i]]);
            b.replace_all(&mut p.mv_class[i]);
            b.replace_all([&mut p.mv_class0_bit[i]]);
            b.replace_all(&mut p.mv_bits[i]);
        }
        for i in 0..2 {
            b.replace_all(p.mv_class0_fr[i].iter_mut().flatten());
            b.replace_all(&mut p.mv_fr[i]);
        }
        if k.high_precision {
            for i in 0..2 {
                b.replace_all([&mut p.mv_class0_hp[i], &mut p.mv_hp[i]]);
            }
        }
    }
    Ok(Modes { tx, reference })
}

/// Moves a probability toward what was counted (clause 8.4.1).
// TODO(rusty-bends-overhaul): the result lies between the old probability and the counted one, and
// is never zero.
fn merge(p: &mut u8, [zeros, ones]: [u32; 2], (enough, most): (u32, u32)) {
    let n = u64::from(zeros) + u64::from(ones);
    if n == 0 {
        return;
    }
    let seen = ((u64::from(zeros) * 256 + n / 2) / n).clamp(1, 255) as u32;
    let weight = most * n.min(u64::from(enough)) as u32 / enough;
    *p = ((u32::from(*p) * (256 - weight) + seen * weight + 128) >> 8) as u8;
}

/// The same for every node of a decoding tree: node `i` has its two ways at `2 * i`, a positive one
/// leads to another node (at that place), the others are symbols (clause 8.4.2).
fn merge_tree(tree: &[i8], at: usize, p: &mut [u8], counts: &[u32], how: (u32, u32)) -> u32 {
    let way = |i: usize, p: &mut [u8]| match tree[i] {
        next if next > 0 => merge_tree(tree, next as usize, p, counts, how),
        symbol => counts[usize::from(symbol.unsigned_abs())],
    };
    let ways = [way(at, p), way(at + 1, p)];
    merge(&mut p[at / 2], ways, how);
    ways[0].saturating_add(ways[1])
}

const INTRA_MODE: [i8; 18] = [0, 2, -9, 4, -1, 6, 8, 12, -2, 10, -4, -5, -3, 14, -8, 16, -6, -7];
const MV_CLASS: [i8; 20] = [0, 2, -1, 4, 6, 8, -2, -3, 10, 12, -4, -5, -6, 14, 16, 18, -7, -8, -9, -10];
/// Symbols in order, each with a bit that ends the search.
const ROW: [i8; 6] = [0, 2, -1, 4, -2, -3];
const ROW_OF_3: [i8; 4] = [0, 2, -1, -2];
const ROW_OF_2: [i8; 2] = [0, -1];

/// What a frame leaves behind: `used`, the probabilities it was decoded with, with all that adapt
/// computed from `before`, those it started from.
pub(super) fn adapt(before: &Probs, used: &Probs, c: &Counts, m: Modes, k: Kind, after_key: bool) -> Probs {
    let mut p = used.clone();
    let how = (24, if after_key && !k.intra { 128 } else { 112 });
    p.coef = before.coef;
    let counted = c.token.iter().flatten().flatten().flatten().flatten().zip(c.more.iter().flatten().flatten().flatten().flatten());
    for (p, (t, more)) in p.coef.iter_mut().flatten().flatten().flatten().flatten().zip(counted) {
        merge(&mut p[2], [t[1], t[2]], how);
        merge(&mut p[1], [t[0], t[1].saturating_add(t[2])], how);
        merge(&mut p[0], *more, how);
    }
    if k.intra {
        return p;
    }
    let how = (20, 128);
    macro_rules! each {
        ($($name:ident),*) => {$(
            p.$name = before.$name;
            p.$name.iter_mut().zip(&c.$name).for_each(|(p, c)| merge(p, *c, how));
        )*};
    }
    macro_rules! trees {
        ($($name:ident: $tree:expr),*) => {$(
            p.$name = before.$name;
            p.$name.iter_mut().zip(&c.$name).for_each(|(p, c)| { merge_tree(&$tree, 0, p, c, how); });
        )*};
    }
    each!(is_inter, comp_mode, comp_ref, skip, mv_sign, mv_class0_bit);
    trees!(y_mode: INTRA_MODE, uv_mode: INTRA_MODE, partition: ROW, mv_class: MV_CLASS, mv_fr: ROW);
    p.inter_mode = before.inter_mode;
    p.inter_mode.iter_mut().flatten().zip(c.inter_mode.iter().flatten()).for_each(|(p, c)| merge(p, *c, how));
    p.single_ref = before.single_ref;
    p.single_ref.iter_mut().flatten().zip(c.single_ref.iter().flatten()).for_each(|(p, c)| merge(p, *c, how));
    p.mv_bits = before.mv_bits;
    p.mv_bits.iter_mut().flatten().zip(c.mv_bits.iter().flatten()).for_each(|(p, c)| merge(p, *c, how));
    p.mv_joint = before.mv_joint;
    merge_tree(&ROW, 0, &mut p.mv_joint, &c.mv_joint, how);
    p.mv_class0_fr = before.mv_class0_fr;
    for (p, c) in p.mv_class0_fr.iter_mut().flatten().zip(c.mv_class0_fr.iter().flatten()) {
        merge_tree(&ROW, 0, p, c, how);
    }
    if k.switchable_filter {
        trees!(interp_filter: ROW_OF_3);
    }
    if m.tx == 4 {
        p.tx = before.tx;
        for ctx in 0..2 {
            merge_tree(&ROW_OF_2, 0, &mut p.tx[1][ctx], &c.tx[1][ctx], how);
            merge_tree(&ROW_OF_3, 0, &mut p.tx[2][ctx], &c.tx[2][ctx], how);
            merge_tree(&ROW, 0, &mut p.tx[3][ctx], &c.tx[3][ctx], how);
        }
    }
    if k.high_precision {
        each!(mv_class0_hp, mv_hp);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::super::vp9_tables::DEFAULT;
    use super::*;

    /// The specification gives the distances as a table; this is how it goes on after row two.
    #[test]
    fn coded_steps_stand_for_the_distances_of_the_specification() {
        let of = |r: std::ops::Range<u32>| r.map(|s| distance(s).unwrap()).collect::<Vec<_>>();
        assert_eq!(of(0..4), [7, 20, 33, 46]);
        assert_eq!(of(18..34), [241, 254, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15]);
        assert_eq!(of(36..40), [18, 19, 21, 22]);
        assert_eq!(of(248..255), [248, 249, 250, 251, 252, 253, 253]);
        assert_eq!(distance(255), None);
        let mut all = of(0..254);
        all.sort_unstable();
        assert_eq!(all, (1..=254).collect::<Vec<_>>(), "every distance once");
    }

    #[test]
    fn a_probability_can_move_anywhere_but_to_zero() {
        for p in 1..=255u8 {
            let mut to: Vec<u8> = (0..254).map(|s| moved(s, p).unwrap()).collect();
            to.sort_unstable();
            to.dedup();
            assert_eq!(to.len(), 254, "{p}");
            assert!(!to.contains(&p) && to[0] > 0);
        }
    }

    #[test]
    fn literals_come_out_of_the_arithmetic_code() {
        // With a probability of one half the code is nearly the plain bits; made with the encoder
        // side of clause 9.2, below.
        let bits = [false, true, true, false, false, true, false, true, true, true, false, true];
        let data = encode(&bits.map(|b| (128, b)));
        let mut b = Bools::new(&data).unwrap();
        assert_eq!(b.literal(12), bits.iter().fold(0, |v, b| v << 1 | u32::from(*b)));
        let skewed: Vec<(u8, bool)> = (0..400u32).map(|i| ((i * 37 % 255 + 1) as u8, i * i % 7 < 3)).collect();
        let data = encode(&skewed);
        let mut b = Bools::new(&data).unwrap();
        assert!(skewed.iter().all(|(p, v)| b.bool(*p) == *v));
        assert!(Bools::new(&[]).is_err());
        assert!(Bools::new(&[0xff, 0]).is_err(), "the first bit must be zero");
    }

    /// Exact arithmetic encoder: the low end of the interval as a long binary number.
    fn encode(symbols: &[(u8, bool)]) -> Vec<u8> {
        let mut low = vec![0u8; symbols.len() + 16];
        let (mut range, mut bit) = (255u32, 0usize);
        let add = |low: &mut Vec<u8>, v: u32, bit: usize| {
            // the interval's unit is bit `bit + 7`
            let mut carry = u64::from(v) << (8 - (bit + 7) % 8 - 1);
            let mut at = (bit + 7) / 8;
            while carry > 0 {
                carry += u64::from(low[at]);
                low[at] = carry as u8;
                carry >>= 8;
                if carry > 0 {
                    at -= 1;
                }
            }
        };
        for (p, v) in std::iter::once(&(128, false)).chain(symbols) {
            let split = 1 + ((range - 1) * u32::from(*p) >> 8);
            if *v {
                add(&mut low, split, bit);
                range -= split;
            } else {
                range = split;
            }
            while range < 128 {
                range *= 2;
                bit += 1;
            }
        }
        low
    }

    #[test]
    fn a_header_that_changes_nothing_leaves_the_probabilities() {
        let kind = Kind { lossless: false, intra: false, switchable_filter: true, high_precision: true, both_sides: true };
        // transform choice per block, then no update anywhere
        let mut s = vec![(128, true), (128, true), (128, true)];
        s.extend([(252, false); 2 + 4 + 6]);
        s.extend([(128, false); 4]);
        s.extend([(252, false); 3 + 21 + 8 + 4]);
        s.extend([(128, true), (128, true)]);
        s.extend([(252, false); 5 + 10 + 5 + 36 + 48]);
        // the last motion vector probability is sent
        s.extend([(252, false); 3 + 2 * 22 + 2 * 9 + 3]);
        s.extend([(252, true), (128, true), (128, false), (128, false), (128, false), (128, false), (128, false), (128, true)]);
        let mut p = DEFAULT;
        assert_eq!(read(&encode(&s), kind, &mut p).unwrap(), Modes { tx: 4, reference: 2 });
        assert_eq!(p.mv_hp, [128, 0x83]);
        p.mv_hp = DEFAULT.mv_hp;
        assert!(p == DEFAULT);
    }

    #[test]
    fn counted_symbols_pull_the_probabilities() {
        let mut p = 128;
        merge(&mut p, [20, 0], (20, 128));
        assert_eq!(p, 192, "half way to 255");
        merge(&mut p, [0, 0], (20, 128));
        assert_eq!(p, 192);
        let mut p = 200;
        merge(&mut p, [u32::MAX, u32::MAX], (24, 112));
        assert_eq!(p, 169);
        // a tree: only the nodes on the way to a counted symbol move
        let mut p = DEFAULT.y_mode[0];
        let mut c = [0; 10];
        c[9] = 1000;
        assert_eq!(merge_tree(&INTRA_MODE, 0, &mut p, &c, (20, 128)), 1000);
        assert_eq!((p[0], p[1]), (33, 144));
        assert_eq!(p[2..], DEFAULT.y_mode[0][2..]);
        let kind = Kind { lossless: false, intra: true, switchable_filter: false, high_precision: false, both_sides: false };
        let out = adapt(&DEFAULT, &DEFAULT, &Counts::default(), Modes { tx: 3, reference: 0 }, kind, false);
        assert!(out == DEFAULT, "nothing counted, nothing changed");
    }

    #[test]
    fn every_tree_reaches_each_symbol_once() {
        for (tree, n) in [(&INTRA_MODE[..], 10), (&MV_CLASS, 11), (&ROW, 4), (&ROW_OF_3, 3), (&ROW_OF_2, 2)] {
            let mut seen: Vec<_> = tree.iter().filter(|w| **w <= 0).map(|w| -w).collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..n).collect::<Vec<i8>>());
        }
    }
}
