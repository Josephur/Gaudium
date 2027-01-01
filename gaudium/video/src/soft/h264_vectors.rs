//! Vectors and references of inter macroblocks (ITU-T H.264, clause 8.4.1).

use super::h264_reader::{Kind, Macroblock, Part};
use std::sync::Arc;

pub(super) type Vector = [i16; 2];

/// The vectors of a macroblock, kept with the picture for later ones and for the edge filter.
#[derive(Clone, Copy, Debug)]
pub(super) struct Motion {
    /// For each list and 4x4 block; zero where the list is not used.
    pub mv: [[Vector; 16]; 2],
    /// Reference number for each list and 8x8 block, or -1.
    pub refs: [[i8; 4]; 2],
    /// Which picture that is, or 0.
    pub of: [[u32; 4]; 2],
}

impl Motion {
    pub const NONE: Self = Self { mv: [[[0; 2]; 16]; 2], refs: [[-1; 4]; 2], of: [[0; 4]; 2] };
}

/// What the vectors of a slice depend on.
pub(super) struct Sources<'a> {
    /// The pictures in both lists; `None` for one that is missing.
    pub of: [Vec<Option<u32>>; 2],
    pub spatial: bool,
    /// Take vectors of another picture from the corners of its macroblocks only.
    pub corners: bool,
    /// The vectors of the first picture of list 1, and whether it is a short-term reference.
    pub other: Option<(&'a [Motion], bool)>,
    /// For temporal prediction: how far each picture of list 0 is on the way to that one, in 256ths;
    /// `None` for a long-term reference or no distance.
    pub distance: Vec<Option<i32>>,
}

/// Clause 8.4.1.2.3: the part of the way from picture order `from` to `to` at which `now` is.
pub(super) fn distance(now: i32, from: i32, to: i32) -> Option<i32> {
    let near = |a: i32, b: i32| a.wrapping_sub(b).clamp(-128, 127);
    let (tb, td) = (near(now, from), near(to, from));
    if td == 0 {
        return None;
    }
    let tx = (16384 + (td / 2).abs()) / td;
    Some(((tb * tx + 32) >> 6).clamp(-1024, 1023))
}

/// The macroblocks around one that belong to its slice.
#[derive(Clone, Copy)]
pub(super) struct Around {
    pub left: Option<usize>,
    pub above: Option<usize>,
    pub right: Option<usize>,
    pub corner: Option<usize>,
}

/// Not there: outside of the slice, or later in it.
const ABSENT: i8 = -2;
const WIDTH: usize = 6;

/// References and vectors of one list, for the 4x4 blocks of a macroblock with a row above, a column
/// to the left and one to the right.
struct Grid {
    refs: [i8; 5 * WIDTH],
    mv: [Vector; 5 * WIDTH],
}

impl Grid {
    fn new(motion: &[Motion], around: &Around, l: usize) -> Self {
        let mut g = Self { refs: [ABSENT; 5 * WIDTH], mv: [[0; 2]; 5 * WIDTH] };
        let mut take = |to: usize, at: Option<usize>, block: usize| {
            if let Some(m) = at.map(|at| &motion[at]) {
                g.refs[to] = m.refs[l][block / 8 * 2 + block % 4 / 2];
                g.mv[to] = m.mv[l][block];
            }
        };
        take(0, around.corner, 15);
        (0..4).for_each(|x| take(1 + x, around.above, 12 + x));
        take(5, around.right, 12);
        (0..4).for_each(|y| take(WIDTH * (y + 1), around.left, 4 * y + 3));
        g
    }

    fn fill(&mut self, [x, y, w, h]: [usize; 4], r: i8, mv: Vector) {
        for row in y + 1..=y + h {
            let at = WIDTH * row + x + 1;
            self.refs[at..at + w].fill(r);
            self.mv[at..at + w].fill(mv);
        }
    }

    /// The blocks to the left of a part, above it, and above it to the right, or if that is not there
    /// to the left (clause 8.4.1.3.2).
    fn near(&self, x: usize, y: usize, w: usize) -> [(i8, Vector); 3] {
        let at = WIDTH * y + x + 1;
        let c = if self.refs[at + w] == ABSENT { at - 1 } else { at + w };
        [at + WIDTH - 1, at, c].map(|i| (self.refs[i], self.mv[i]))
    }

    /// Clauses 8.4.1.3 and 8.4.1.3.1.
    fn predict(&self, [x, y, w, h]: [usize; 4], r: i8) -> Vector {
        let n @ [a, b, c] = self.near(x, y, w);
        let side = match (w, h) {
            (4, 2) => Some(if y == 0 { b } else { a }),
            (2, 4) => Some(if x == 0 { a } else { c }),
            _ => None,
        };
        if let Some((_, mv)) = side.filter(|s| s.0 == r) {
            return mv;
        }
        if b.0 == ABSENT && c.0 == ABSENT && a.0 != ABSENT {
            return a.1;
        }
        let mut same = n.iter().filter(|n| n.0 == r);
        if let (Some(one), None) = (same.next(), same.next()) {
            return one.1;
        }
        [0, 1].map(|k| {
            let (a, b, c) = (a.1[k], b.1[k], c.1[k]);
            a.max(b).min(a.min(b).max(c))
        })
    }
}

/// The blocks of an 8x8 block `q`.
fn blocks(q: usize) -> [usize; 4] {
    let at = q / 2 * 8 + q % 2 * 2;
    [at, at + 1, at + 4, at + 5]
}

/// The lowest reference number around, not counting blocks without one (clause 8.4.1.2.2).
fn lowest(around: [i8; 3]) -> i8 {
    around.into_iter().filter(|&r| r >= 0).min().unwrap_or(-1)
}

/// What a macroblock or 8x8 block without vectors of its own gets.
enum Direct {
    /// The references, their vectors, and whether each may be zero instead.
    Spatial([i8; 2], [Vector; 2]),
    Temporal,
}

impl Direct {
    fn new(s: &Sources, g: &[Grid; 2]) -> Self {
        if !s.spatial {
            return Self::Temporal;
        }
        let refs = g.each_ref().map(|g| lowest(g.near(0, 0, 4).map(|n| n.0)));
        if refs == [-1; 2] {
            return Self::Spatial([0; 2], [[0; 2]; 2]);
        }
        Self::Spatial(refs, [0, 1].map(|l| if refs[l] < 0 { [0; 2] } else { g[l].predict([0, 0, 4, 4], refs[l]) }))
    }

    /// Fills the 8x8 block `q` of macroblock `at`.
    fn fill(&self, s: &Sources, at: usize, q: usize, m: &mut Motion) -> Result<(), &'static str> {
        let (other, short) = s.other.ok_or(MISSING)?;
        let col = &other[at];
        // The outer corner of the block.
        let corner = q / 2 * 12 + q % 2 * 3;
        let l = usize::from(col.refs[0][q] < 0);
        match self {
            Self::Spatial(refs, mv) => {
                for b in blocks(q) {
                    let c = col.mv[l][if s.corners { corner } else { b }];
                    let still = short && col.refs[l][q] == 0 && c.iter().all(|v| (-1..=1).contains(v));
                    for l in 0..2 {
                        m.mv[l][b] = if refs[l] == 0 && still { [0; 2] } else { mv[l] };
                    }
                }
                for l in 0..2 {
                    m.refs[l][q] = refs[l];
                }
            }
            Self::Temporal => {
                let r = if col.refs[l][q] < 0 {
                    0
                } else {
                    s.of[0].iter().position(|o| *o == Some(col.of[l][q])).ok_or(MISSING)?
                };
                for b in blocks(q) {
                    let c = col.mv[l][if s.corners { corner } else { b }];
                    let d = s.distance.get(r).copied().flatten();
                    m.mv[0][b] = d.map_or(c, |d| c.map(|v| ((d * i32::from(v) + 128) >> 8) as i16));
                    m.mv[1][b] = if d.is_some() { [0, 1].map(|k| m.mv[0][b][k].wrapping_sub(c[k])) } else { [0; 2] };
                }
                (m.refs[0][q], m.refs[1][q]) = (r as i8, 0);
            }
        }
        Ok(())
    }
}

const MISSING: &str = "a picture that is needed for a later one is missing";

/// Which pictures the macroblocks of a picture take from: what [`derive`] finds, without the vectors.
/// Pictures have a number from 1.
#[derive(Debug, Default)]
pub(crate) struct Taken {
    width: usize,
    /// Reference number for each list and 8x8 block, or -1.
    refs: Vec<[[i8; 4]; 2]>,
    /// The picture that a later one finds for each 8x8 block: that of list 0 or else of list 1, or 0.
    of: Vec<[u32; 4]>,
}

/// What [`Taken::add`] has to know of a slice.
pub(crate) struct Lists {
    /// The pictures of both lists, 0 for one that is missing.
    pub of: [Vec<u32>; 2],
    pub spatial: bool,
    /// The first picture of list 1.
    pub other: Option<Arc<Taken>>,
    pub first_mb: usize,
}

impl Taken {
    pub fn new(width: usize, height: usize) -> Self {
        Self { width, refs: vec![[[-1; 4]; 2]; width * height], of: vec![[0; 4]; width * height] }
    }

    /// Adds macroblock `at`, or says that it takes from a picture that is missing.
    // TODO(proof #1217): refuses a macroblock if and only if `derive` does.
    pub fn add(&mut self, s: &Lists, at: usize, mb: &Macroblock) -> Result<(), &'static str> {
        let mut refs = [[-1; 4]; 2];
        let every = [Part { lists: 0, ..Part::default() }];
        let parts = match mb.kind {
            Kind::Skipped => {
                refs[0] = [0; 4];
                &[][..]
            }
            Kind::Direct => &every,
            Kind::Parts => &mb.parts[..mb.count],
            _ => &[],
        };
        for p in parts.iter().filter(|p| p.lists != 0) {
            for (l, refs) in refs.iter_mut().enumerate().filter(|(l, _)| p.lists >> l & 1 != 0) {
                for (y, x) in (p.y / 2..(p.y + p.h).div_ceil(2)).flat_map(|y| (p.x / 2..(p.x + p.w).div_ceil(2)).map(move |x| (y, x))) {
                    refs[2 * y + x] = mb.refs[l][p.y / 2 * 2 + p.x / 2] as i8;
                }
            }
        }
        if parts.iter().any(|p| p.lists == 0) {
            let near = self.near(s, at);
            let other = s.other.as_ref().ok_or(MISSING)?;
            for q in (0..4).filter(|q| mb.kind == Kind::Direct || parts.iter().any(|p| p.lists == 0 && p.y / 2 * 2 + p.x / 2 == *q)) {
                let [a, b] = if s.spatial {
                    if near == [-1; 2] { [0; 2] } else { near }
                } else {
                    let of = *other.of.get(at).ok_or(MISSING)?;
                    let place = if of[q] == 0 { Some(0) } else { s.of[0].iter().position(|o| *o == of[q]) };
                    [place.ok_or(MISSING)? as i8, 0]
                };
                (refs[0][q], refs[1][q]) = (a, b);
            }
        }
        let mut of = [0; 4];
        for (l, q) in [(1, 0), (1, 1), (1, 2), (1, 3), (0, 0), (0, 1), (0, 2), (0, 3)] {
            if let Ok(r) = usize::try_from(refs[l][q]) {
                of[q] = s.of[l].get(r).copied().filter(|&o| o != 0).ok_or(MISSING)?;
            }
        }
        (self.refs[at], self.of[at]) = (refs, of);
        Ok(())
    }

    /// The reference numbers that a spatial macroblock takes from the ones around it (as [`Direct::new`]).
    fn near(&self, s: &Lists, at: usize) -> [i8; 2] {
        let (x, w) = (at % self.width, self.width);
        let there = |ok: bool, back: usize| (ok && at >= s.first_mb + back).then(|| &self.refs[at - back]);
        let (left, above) = (there(x > 0, 1), there(true, w));
        let right = there(x + 1 < w, w - 1).map(|r| (r, 2)).or(there(x > 0, w + 1).map(|r| (r, 3)));
        [0, 1].map(|l| lowest([left.map_or(-1, |r| r[l][1]), above.map_or(-1, |r| r[l][2]), right.map_or(-1, |(r, q)| r[l][q])]))
    }
}

/// The vectors of macroblock `at`, which is not intra.
// TODO(proof #1217): every reference number that comes out names a picture of its list.
pub(super) fn derive(s: &Sources, motion: &[Motion], around: &Around, at: usize, mb: &Macroblock) -> Result<Motion, &'static str> {
    let mut m = Motion::NONE;
    let mut g = [0, 1].map(|l| Grid::new(motion, around, l));
    match mb.kind {
        Kind::Skipped => {
            let [a, b, _] = g[0].near(0, 0, 4);
            let still = |n: (i8, Vector)| n.0 == ABSENT || n == (0, [0; 2]);
            m.refs[0] = [0; 4];
            if !still(a) && !still(b) {
                m.mv[0] = [g[0].predict([0, 0, 4, 4], 0); 16];
            }
        }
        Kind::Direct => {
            let d = Direct::new(s, &g);
            (0..4).try_for_each(|q| d.fill(s, at, q, &mut m))?;
        }
        _ => {
            let parts = &mb.parts[..mb.count];
            let direct = parts.iter().any(|p| p.lists == 0).then(|| Direct::new(s, &g));
            for p in parts {
                let q = p.y / 2 * 2 + p.x / 2;
                if let Some(d) = direct.as_ref().filter(|_| p.lists == 0) {
                    d.fill(s, at, q, &mut m)?;
                    for b in blocks(q) {
                        for (l, g) in g.iter_mut().enumerate() {
                            g.fill([b % 4, b / 4, 1, 1], m.refs[l][q], m.mv[l][b]);
                        }
                    }
                    continue;
                }
                let place = [p.x, p.y, p.w, p.h];
                for (l, g) in g.iter_mut().enumerate() {
                    if p.lists >> l & 1 == 0 {
                        g.fill(place, -1, [0; 2]);
                        continue;
                    }
                    let r = mb.refs[l][q] as i8;
                    let (likely, diff) = (g.predict(place, r), mb.diff[l][4 * p.y + p.x]);
                    let mv = [0, 1].map(|k| likely[k].wrapping_add(diff[k]));
                    g.fill(place, r, mv);
                    for y in p.y..p.y + p.h {
                        m.mv[l][4 * y + p.x..][..p.w].fill(mv);
                        for x in p.x..p.x + p.w {
                            m.refs[l][y / 2 * 2 + x / 2] = r;
                        }
                    }
                }
            }
        }
    }
    for l in 0..2 {
        for q in 0..4 {
            if let Ok(r) = usize::try_from(m.refs[l][q]) {
                m.of[l][q] = s.of[l].get(r).copied().flatten().ok_or(MISSING)?;
            }
        }
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Slices of any macroblocks and lists, one after the other in 200 pictures of 5x4 macroblocks.
    #[test]
    fn the_short_way_takes_and_refuses_what_the_long_one_does() {
        let mut state = 7u64;
        let mut below = |n: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % n
        };
        let (w, all) = (5, 20);
        let mut other = (vec![Motion::NONE; all], Arc::new(Taken::new(w, all / w)));
        let mut seen = [0; 2];
        for _ in 0..200 {
            let (mut motion, mut taken) = (vec![Motion::NONE; all], Taken::new(w, all / w));
            let mut at = 0;
            while at < all {
                let (first, end) = (at, at + 1 + below(all - at));
                let b = below(3) > 0;
                // Pictures 1 to 4; seldom one is missing.
                let of = [0, 1].map(|l| (0..if l == 0 || b { 1 + below(4) } else { 0 }).map(|_| if below(40) == 0 { 0 } else { 1 + below(4) as u32 }).collect::<Vec<_>>());
                let is = |v: &Vec<u32>| v.iter().map(|&o| (o > 0).then_some(o)).collect::<Vec<_>>();
                let has = b && of[1][0] > 0;
                let long = Sources {
                    of: of.each_ref().map(is),
                    spatial: below(2) > 0,
                    corners: true,
                    other: has.then_some((&other.0[..], true)),
                    distance: vec![Some(128); of[0].len()],
                };
                let short = Lists { of: of.clone(), spatial: long.spatial, other: has.then(|| other.1.clone()), first_mb: first };
                for i in first..end {
                    let mut mb = Macroblock::new(26);
                    let kind = below(8);
                    mb.kind = match kind {
                        0 => Kind::Whole(2),
                        1 | 2 => if b { Kind::Direct } else { Kind::Skipped },
                        _ => Kind::Parts,
                    };
                    let lists = |n: usize| if b { 1 + n as u8 % 3 } else { 1 };
                    match kind {
                        3 => (mb.count, mb.parts[0]) = (1, Part { x: 0, y: 0, w: 4, h: 4, lists: lists(below(3)) }),
                        4 | 5 => {
                            mb.count = 2;
                            for k in 0..2 {
                                let lists = lists(below(3));
                                mb.parts[k] = if kind == 4 { Part { x: 0, y: 2 * k, w: 4, h: 2, lists } } else { Part { x: 2 * k, y: 0, w: 2, h: 4, lists } };
                            }
                        }
                        _ => {
                            for q in 0..4 {
                                let (tall, lists) = (1 + below(2), if b && below(2) == 0 { 0 } else { lists(below(3)) });
                                for y in (0..2).step_by(tall) {
                                    mb.parts[mb.count] = Part { x: q % 2 * 2, y: q / 2 * 2 + y, w: 2, h: tall, lists };
                                    mb.count += 1;
                                }
                            }
                        }
                    }
                    for p in &mb.parts[..mb.count] {
                        for l in (0..2).filter(|l| p.lists >> l & 1 != 0) {
                            let r = if p.y % 2 == 0 { below(of[l].len()) as u8 } else { mb.refs[l][p.y / 2 * 2 + p.x / 2] };
                            for q in 0..4 {
                                if (p.x / 2..(p.x + p.w).div_ceil(2)).contains(&(q % 2)) && (p.y / 2..(p.y + p.h).div_ceil(2)).contains(&(q / 2)) {
                                    mb.refs[l][q] = r;
                                }
                            }
                        }
                    }
                    let mine = |back: usize, there: bool| (there && i >= first + back).then(|| i - back);
                    let x = i % w;
                    let around = Around { left: mine(1, x > 0), above: mine(w, true), right: mine(w - 1, x + 1 < w), corner: mine(w + 1, x > 0) };
                    let found = if kind == 0 { Ok(Motion::NONE) } else { derive(&long, &motion, &around, i, &mb) };
                    let same = taken.add(&short, i, &mb);
                    assert_eq!(found.as_ref().map(|_| ()).map_err(|e| *e), same, "{:?} {:?} {of:?}", mb.kind, &mb.parts[..mb.count]);
                    seen[usize::from(found.is_ok())] += 1;
                    // (one that is refused ends the picture; here it stays without references)
                    let Ok(m) = found else { continue };
                    assert_eq!(m.refs, taken.refs[i]);
                    let first = std::array::from_fn(|q| m.of[usize::from(m.refs[0][q] < 0)][q]);
                    assert_eq!(first, taken.of[i]);
                    motion[i] = m;
                }
                at = end;
            }
            other = (motion, Arc::new(taken));
        }
        assert!(seen[0] > 50 && seen[1] > 3000, "{seen:?}");
    }
}
