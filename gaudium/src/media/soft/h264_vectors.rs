//! Vectors and references of inter macroblocks (ITU-T H.264, clause 8.4.1).

use super::h264_reader::{Kind, Macroblock};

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
        // The lowest reference number around, not counting blocks without one (clause 8.4.1.2.2).
        let refs = g.each_ref().map(|g| g.near(0, 0, 4).iter().map(|n| n.0).filter(|&r| r >= 0).min().unwrap_or(-1));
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

/// The vectors of macroblock `at`, which is not intra.
// TODO(rusty-bends-overhaul): every reference number that comes out names a picture of its list.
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
