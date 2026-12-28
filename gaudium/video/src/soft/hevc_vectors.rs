//! Motion vectors (ITU-T H.265, clause 8.5.3.2).

use super::hevc_cabac::Split;

pub(super) type Vector = [i16; 2];

/// Motion of a block of 4x4 samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Motion {
    /// By list, in quarter samples; zero where the list is not used.
    pub mv: [Vector; 2],
    /// Reference numbers, or -1.
    pub refs: [i8; 2],
    /// The pictures behind them: one number for each picture.
    pub pictures: [u8; 2],
}

impl Motion {
    /// Of an intra block.
    pub const NONE: Self = Self { mv: [[0; 2]; 2], refs: [-1; 2], pictures: [u8::MAX; 2] };

    pub fn used(&self) -> bool {
        self.refs != [-1; 2]
    }

    fn set(&mut self, l: usize, mv: Vector, reference: usize, lists: &Lists) {
        (self.mv[l], self.refs[l], self.pictures[l]) = (mv, reference as i8, lists.picture[l][reference]);
    }

    fn drop_second(&mut self) {
        (self.mv[1], self.refs[1], self.pictures[1]) = ([0; 2], -1, u8::MAX);
    }
}

/// The references of a slice by list and number: how many, their order, whether they are long-term ones,
/// and their pictures.
#[derive(Clone, Default)]
pub(super) struct Lists {
    pub count: [usize; 2],
    pub order: [[i32; 16]; 2],
    pub long: [[bool; 16]; 2],
    pub picture: [[u8; 16]; 2],
}

/// What stays of the motion of a finished picture: one block of 4x4 of every 16x16.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Old {
    mv: [Vector; 2],
    /// Order of the references.
    order: [i32; 2],
    /// 0 for an unused list, 1 for a short-term and 2 for a long-term reference.
    kind: [u8; 2],
}

impl Old {
    pub fn new(m: &Motion, lists: &Lists) -> Self {
        let mut o = Self { mv: m.mv, ..Self::default() };
        for l in 0..2 {
            if let Ok(r) = usize::try_from(m.refs[l]) {
                (o.order[l], o.kind[l]) = (lists.order[l][r], 1 + u8::from(lists.long[l][r]));
            }
        }
        o
    }
}

/// The picture that vectors are taken from.
#[derive(Clone, Copy)]
pub(super) struct Collocated<'a> {
    pub motion: &'a [Old],
    pub order: i32,
    /// The list to use where a block has two references and some picture comes later.
    pub list: usize,
}

/// What the vectors of a slice depend on.
pub(super) struct Field<'a> {
    pub lists: &'a Lists,
    /// Order of the current picture.
    pub order: i32,
    pub two_lists: bool,
    pub merge_level: u32,
    pub candidates: usize,
    pub collocated: Option<Collocated<'a>>,
    /// No reference comes later than the current picture.
    pub only_back: bool,
    pub width: i32,
    pub height: i32,
    pub ctb: u32,
}

/// A prediction block: its coding block, itself, and which one it is there.
#[derive(Clone, Copy)]
pub(super) struct Spot {
    pub cb: [i32; 2],
    pub cb_size: i32,
    pub at: [i32; 2],
    pub size: [i32; 2],
    pub number: usize,
    pub split: Split,
}

/// Scales a vector by the distances of two pairs of pictures (equations 8-179 to 8-183).
// TODO(rusty-bends-overhaul): no distance of zero is divided by, and every result is in 16 bits.
fn scale(mv: Vector, from: i32, to: i32) -> Vector {
    let (td, tb) = (from.clamp(-128, 127), to.clamp(-128, 127));
    if td == 0 {
        return mv;
    }
    let tx = (16384 + (td.abs() >> 1)) / td;
    let factor = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    mv.map(|v| {
        let p = factor * i32::from(v);
        (p.signum() * ((p.abs() + 127) >> 8)).clamp(-32768, 32767) as i16
    })
}

impl Field<'_> {
    fn away(&self, l: usize, r: usize) -> i32 {
        self.order.wrapping_sub(self.lists.order[l][r])
    }

    /// Clause 8.5.3.2.8.
    fn temporal(&self, s: &Spot, l: usize, r: usize) -> Option<Vector> {
        let c = self.collocated?;
        let [x, y] = [s.at[0] + s.size[0], s.at[1] + s.size[1]];
        let corner = if s.at[1] >> self.ctb == y >> self.ctb && y < self.height && x < self.width { self.there(&c, [x, y], l, r) } else { None };
        corner.or_else(|| self.there(&c, [s.at[0] + s.size[0] / 2, s.at[1] + s.size[1] / 2], l, r))
    }

    /// Clause 8.5.3.2.9.
    fn there(&self, c: &Collocated, at: [i32; 2], l: usize, r: usize) -> Option<Vector> {
        let stride = (self.width as usize).div_ceil(16);
        let o = c.motion[(at[1] >> 4) as usize * stride + (at[0] >> 4) as usize];
        let from = match o.kind {
            [0, 0] => return None,
            [0, _] => 1,
            [_, 0] => 0,
            _ if self.only_back => l,
            _ => c.list,
        };
        let long = self.lists.long[l][r];
        if long != (o.kind[from] == 2) {
            return None;
        }
        let (then, now) = (c.order.wrapping_sub(o.order[from]), self.away(l, r));
        Some(if long || then == now { o.mv[from] } else { scale(o.mv[from], then, now) })
    }

    /// The motion of a merged block (clause 8.5.3.2.2). `near`: the motion at a place outside of the block,
    /// if that is there and has one.
    pub fn merge(&self, s: &Spot, index: usize, near: impl Fn(&Spot, [i32; 2]) -> Option<Motion>) -> Motion {
        let whole = s.size;
        let mut s = *s;
        if self.merge_level > 2 && s.cb_size == 8 {
            s = Spot { at: s.cb, size: [8; 2], number: 0, split: Split::Whole, ..s };
        }
        let mut m = self.candidate(&s, index, near);
        if whole[0] + whole[1] == 12 && m.refs[0] >= 0 && m.refs[1] >= 0 {
            m.drop_second();
        }
        m
    }

    fn candidate(&self, s: &Spot, index: usize, near: impl Fn(&Spot, [i32; 2]) -> Option<Motion>) -> Motion {
        let ([x, y], [w, h]) = (s.at, s.size);
        let look = |at: [i32; 2]| if at.map(|v| v >> self.merge_level) == s.at.map(|v| v >> self.merge_level) { None } else { near(s, at) };
        let (beside, below) = match s.split {
            Split::Halves { across } | Split::Uneven { across, .. } if s.number == 1 => (!across, across),
            _ => (false, false),
        };
        let mut list = [Motion::NONE; 6];
        let mut n = 0;
        let mut add = |m: Option<Motion>| {
            if let Some(m) = m {
                list[n] = m;
                n += 1;
            }
        };
        let left = if beside { None } else { look([x - 1, y + h - 1]) };
        add(left);
        let above = if below { None } else { look([x + w - 1, y - 1]) };
        add(above.filter(|m| left != Some(*m)));
        add(look([x + w, y - 1]).filter(|m| above != Some(*m)));
        add(look([x - 1, y + h]).filter(|m| left != Some(*m)));
        if n < 4 {
            let corner = look([x - 1, y - 1]).filter(|m| left != Some(*m) && above != Some(*m));
            if let Some(m) = corner {
                list[n] = m;
                n += 1;
            }
        }
        if index < n {
            return list[index];
        }
        let mut old = Motion::NONE;
        for l in 0..if self.two_lists { 2 } else { 1 } {
            if let Some(mv) = self.temporal(s, l, 0) {
                old.set(l, mv, 0, self.lists);
            }
        }
        if old.used() {
            list[n] = old;
            n += 1;
        }
        if index < n {
            return list[index];
        }
        if self.two_lists && n > 1 && n < self.candidates {
            // Clause 8.5.3.2.4, with the pairs of table 8-7.
            const PAIRS: [[usize; 2]; 12] = [[0, 1], [1, 0], [0, 2], [2, 0], [1, 2], [2, 1], [0, 3], [3, 0], [1, 3], [3, 1], [2, 3], [3, 2]];
            let first = n;
            for [a, b] in PAIRS.into_iter().take(first * (first - 1)) {
                let (a, b) = (list[a], list[b]);
                let [Ok(r0), Ok(r1)] = [a.refs[0], b.refs[1]].map(usize::try_from) else { continue };
                if self.lists.order[0][r0] == self.lists.order[1][r1] && a.mv[0] == b.mv[1] {
                    continue;
                }
                let mut m = Motion::NONE;
                m.set(0, a.mv[0], r0, self.lists);
                m.set(1, b.mv[1], r1, self.lists);
                if index == n {
                    return m;
                }
                n += 1;
                if n == self.candidates {
                    break;
                }
            }
        }
        // Clause 8.5.3.2.5.
        let refs = if self.two_lists { self.lists.count[0].min(self.lists.count[1]) } else { self.lists.count[0] };
        let r = if index - n < refs { index - n } else { 0 };
        let mut m = Motion::NONE;
        m.set(0, [0; 2], r, self.lists);
        if self.two_lists {
            m.set(1, [0; 2], r, self.lists);
        }
        m
    }

    /// The prediction of the vector to reference `r` of list `l` (clauses 8.5.3.2.6 and 8.5.3.2.7).
    pub fn predict(&self, s: &Spot, l: usize, r: usize, second: usize, near: impl Fn(&Spot, [i32; 2]) -> Option<Motion>) -> Vector {
        let ([x, y], [w, h]) = (s.at, s.size);
        let (order, long) = (self.lists.order[l][r], self.lists.long[l][r]);
        let each = |m: &Motion| [l, 1 - l].map(|k| usize::try_from(m.refs[k]).ok().map(|r| (k, r, m.mv[k])));
        // A vector to the same picture, or one to another picture that is scaled.
        let same = |m: &Motion| each(m).into_iter().flatten().find(|&(k, r, _)| self.lists.order[k][r] == order).map(|v| v.2);
        let scaled = |m: &Motion| {
            let (k, r, mv) = each(m).into_iter().flatten().find(|&(k, r, _)| self.lists.long[k][r] == long)?;
            let from = self.lists.order[k][r];
            Some(if long || from == order { mv } else { scale(mv, self.order.wrapping_sub(from), self.order.wrapping_sub(order)) })
        };
        let left = [near(s, [x - 1, y + h]), near(s, [x - 1, y + h - 1])];
        let above = [[x + w, y - 1], [x + w - 1, y - 1], [x - 1, y - 1]].map(|at| near(s, at));
        let there = left.iter().any(Option::is_some);
        let mut a = left.iter().flatten().find_map(same).or_else(|| left.iter().flatten().find_map(scaled));
        let mut b = above.iter().flatten().find_map(same);
        if !there {
            if b.is_some() {
                a = b;
            }
            b = above.iter().flatten().find_map(scaled);
        }
        let mut list = [a, b.filter(|_| a != b)].into_iter().flatten();
        let first = list.next();
        let other = list.next();
        match (first, other) {
            (Some(a), Some(b)) => [a, b][second],
            (Some(a), None) if second == 0 => a,
            (Some(_), None) => self.temporal(s, l, r).unwrap_or([0; 2]),
            _ if second == 0 => self.temporal(s, l, r).unwrap_or([0; 2]),
            _ => [0; 2],
        }
    }

    /// The motion of a block with vectors of its own: for each list the reference and the vector.
    pub fn own(&self, of: [Option<(usize, Vector)>; 2]) -> Motion {
        let mut m = Motion::NONE;
        for (l, v) in of.into_iter().enumerate() {
            if let Some((r, mv)) = v {
                m.set(l, mv, r, self.lists);
            }
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lists() -> Lists {
        let mut l = Lists { count: [2, 2], ..Lists::default() };
        l.order[0][..2].copy_from_slice(&[4, 0]);
        l.order[1][..2].copy_from_slice(&[12, 16]);
        l.picture[0][..2].copy_from_slice(&[0, 1]);
        l.picture[1][..2].copy_from_slice(&[2, 3]);
        l
    }

    fn field(lists: &Lists, two_lists: bool) -> Field<'_> {
        Field { lists, order: 8, two_lists, merge_level: 2, candidates: 5, collocated: None, only_back: false, width: 64, height: 64, ctb: 4 }
    }

    const SPOT: Spot = Spot { cb: [16, 16], cb_size: 16, at: [16, 16], size: [16, 16], number: 0, split: Split::Whole };

    #[test]
    fn vectors_are_scaled_by_distance() {
        assert_eq!(scale([8, -8], 4, 8), [16, -16]);
        assert_eq!(scale([8, -8], 4, -4), [-8, 8]);
        assert_eq!(scale([5, 5], 0, 4), [5, 5]);
        assert_eq!(scale([i16::MIN, i16::MAX], 1, 127), [i16::MIN, i16::MAX]);
    }

    #[test]
    fn merging_goes_through_all_candidates() {
        let l = lists();
        let f = field(&l, true);
        let a = f.own([Some((0, [4, 0])), None]);
        let b = f.own([None, Some((1, [0, 4]))]);
        let near = |_: &Spot, at: [i32; 2]| match at {
            [15, 31] | [15, 32] => Some(a),
            [31, 15] => Some(b),
            _ => None,
        };
        let got = [0, 1, 2, 3, 4].map(|i| f.merge(&SPOT, i, near));
        // Left, above, both together, then zero vectors.
        assert_eq!(got[..2], [a, b]);
        assert_eq!(got[2], f.own([Some((0, [4, 0])), Some((1, [0, 4]))]));
        assert_eq!(got[3], f.own([Some((0, [0, 0])), Some((0, [0, 0]))]));
        assert_eq!(got[4], f.own([Some((1, [0, 0])), Some((1, [0, 0]))]));
        // A block of 8x4 has one reference at most.
        let small = Spot { size: [8, 4], ..SPOT };
        assert_eq!(f.merge(&small, 4, |_, _| None).refs, [0, -1]);
    }

    #[test]
    fn predictions_take_the_same_picture_first() {
        let l = lists();
        let f = field(&l, true);
        let far = f.own([Some((1, [16, 8])), None]);
        let same = f.own([Some((0, [2, 2])), None]);
        // From picture 0 (8 away) to picture 4 (4 away): half of it.
        assert_eq!(f.predict(&SPOT, 0, 0, 0, |_, at| (at == [15, 31]).then_some(far)), [8, 4]);
        assert_eq!(f.predict(&SPOT, 0, 0, 0, |_, at| if at == [15, 31] { Some(far) } else if at == [15, 32] { Some(same) } else { None }), [2, 2]);
        // Nothing to the left: what is above stands in for it, and the scaled search starts again.
        assert_eq!(f.predict(&SPOT, 0, 0, 0, |_, at| (at[1] == 15).then_some(same)), [2, 2]);
        assert_eq!(f.predict(&SPOT, 0, 0, 1, |_, at| if at == [32, 15] { Some(far) } else if at == [31, 15] { Some(same) } else { None }), [8, 4]);
        assert_eq!(f.predict(&SPOT, 0, 0, 0, |_, _| None), [0, 0]);
    }
}
