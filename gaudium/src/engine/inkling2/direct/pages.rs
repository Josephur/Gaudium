//! The global attention of a wide prompt tile, one page of the caches after the other.
//!
//! A unit is one query head's run of [`RUN`] rows against one page: its scores, its probabilities and its
//! part of the answer. Scores and probabilities stay in SRAM, in the few places of
//! [`crate::engine::direct_pages::joint::Places`] the units take in turn, so the matrix engines score a unit
//! while the TPCs weigh the one before it. Every product and every softmax row is the one a program over all
//! pages at once computes: it sums over the keys of one page and knows nothing of the rows beside it, so
//! each part and each statistic has the same bits.
//!
//! The application is lowered once, for the whole context, and cut into parts ([`Part`]). A part of
//! [`GROUP`] pages names no depth, as the rows find their positions through the tile's cursor. So all but
//! the merge of the pages serve every tile of that width, however much it reads.

use super::kernels::{self, Call, K};
use super::lower::{Lowered, Op, Operand, Work};
use super::bind;
use crate::decisions::{pga_bias_elements, pga_merge_elements, pga_reaches, pga_score_elements};
use crate::engine::direct_dense::f32_tiles;
use crate::engine::direct_pages::joint::{Places, PAGE};
use crate::engine::inkling2::{value_rows, IkDims, PAGES_FROM};
use crate::graph::{DataType as Ty, NodeIoView};
use g2cf_exec::{arena::Span, packets::dag::Operation, tpc::Tensor};
use g2cf_mme_desc::BLayout;
use std::ops::Range;

/// Rows of a unit, one tile of an FP32 product.
const RUN: u64 = 512;
/// Pages of one program.
pub(super) const GROUP: u64 = 4;
/// How many units after its own a unit's value product is issued.
const LAG: u64 = 1;
/// The longest context, in pages, whose tiles attend this way. The programs of a group take about 107 command
/// pages in each of eight applications: 13,700 of 31,549 over 64 pages. Over 256 they would not stay prepared
/// from one tile to the next.
const MOST: u64 = 64;
/// Places the units take in turn. A third one gained nothing (2.04 for 2.02 ms a group of 4 pages).
const TURNS: u64 = 2;
/// Channels of a head.
const WIDTH: u64 = 128;
/// Numbers of a row's statistics in a page.
const STATS: u64 = 2 * 64;
/// Bytes of a unit's scores and of its probabilities.
const PLACE: [u64; 2] = [RUN * PAGE * 4, RUN * PAGE * 2];

/// A part of an application that attends page by page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Part {
    /// Everything up to the queries, the bias and the stored keys and values.
    Front,
    /// The pages from this one on, [`GROUP`] at most.
    Pages(u64),
    /// The merge of the first so many pages.
    Merge(u64),
    /// Everything behind the heads.
    Back,
}

impl Part {
    /// The parts of a tile that reads `nch` of a context's `all` pages, in their order.
    // TODO(proof #1217): the groups cover the first nch pages, each page once, and none begins
    // behind them.
    pub(super) fn all(nch: u64) -> impl Iterator<Item = Self> {
        let groups = (0..nch).step_by(GROUP as usize).map(Self::Pages);
        std::iter::once(Self::Front).chain(groups).chain([Self::Merge(nch), Self::Back])
    }

    /// What a timing calls it.
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Front => "up to the queries",
            Self::Pages(_) => "a group of pages",
            Self::Merge(_) => "the merge",
            Self::Back => "behind the heads",
        }
    }

    /// Its operations in the application `l`.
    // TODO(proof #1217): Front, one of the groups, Merge and Back name every operation once.
    pub(super) fn ops(self, l: &Lowered) -> Result<Range<usize>, String> {
        let [at, merge] = places(l)?;
        Ok(match self {
            Self::Front => 0..at,
            Self::Pages(_) => at..at + 1,
            Self::Merge(_) => at + 1..merge + 1,
            Self::Back => merge + 1..l.ops.len(),
        })
    }
}

/// Where `l` has its pages, and where their merge.
fn places(l: &Lowered) -> Result<[usize; 2], String> {
    let mut at = (0..l.ops.len()).filter(|&i| matches!(l.ops[i].work, Work::Pages(_)));
    let (Some(at), None) = (at.next(), at.next()) else { return Err("an application without one attention of pages".into()) };
    let mut readers = (at + 1..l.ops.len()).filter(|&i| l.ops[at].outputs.iter().any(|o| l.ops[i].inputs.iter().any(|v| v.meets(o))));
    match (readers.next(), readers.next()) {
        (Some(merge), None) if matches!(&l.ops[merge].work, Work::Tpc(c) if matches!(c.kernel, K::Combine | K::CombineP)) => Ok([at, merge]),
        _ => Err(format!("{}: pages without their merge", l.ops[at].node)),
    }
}

/// The application `l` with a merge of its first `nch` pages alone: the pages are the last dim of what it
/// reads, so the others lie behind.
// TODO(proof #1217): the merge reads the first nch pages of the parts and the statistics, and
// nothing behind them.
pub(super) fn merging(mut l: Lowered, nch: u64) -> Result<Lowered, String> {
    let [at, merge] = places(&l)?;
    let Work::Pages(p) = l.ops[at].work else { unreachable!("found above") };
    if nch == 0 || nch > p.pages {
        return Err(format!("a merge of {nch} of {} pages", p.pages));
    }
    let op = &mut l.ops[merge];
    for v in &mut op.inputs[..2] {
        let last = v.dims.last_mut().ok_or("pages without dims")?;
        if *last != p.kv * p.pages || v.offset != 0 {
            return Err(format!("{}: the pages are not its last dim", op.node));
        }
        (*last, v.bytes) = (p.kv * nch, v.bytes / p.pages * nch);
    }
    let Work::Tpc(call) = &mut op.work else { unreachable!("found above") };
    if u64::from(call.scalars[1]) != p.pages {
        return Err(format!("{}: scalars {:?} for {} pages", op.node, call.scalars, p.pages));
    }
    call.scalars[1] = u32::try_from(nch).map_err(|e| e.to_string())?;
    Ok(l)
}

/// The attention of a tile over the pages of a context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Paged {
    /// Rows of the tile, K/V heads, and query heads of each.
    rows: u64,
    kv: u64,
    queries: u64,
    /// The farthest distance with a bias.
    far: u64,
    /// Pages of the caches.
    pages: u64,
}

/// One node of a program.
pub(super) enum Piece {
    Scores(Operation),
    Softmax(Call, Vec<Tensor>),
    Values(Operation),
}

impl Piece {
    /// What a profile calls it.
    pub(super) fn name(&self) -> &'static str {
        match self {
            Self::Scores(_) => "scores",
            Self::Softmax(..) => "softmax",
            Self::Values(_) => "values",
        }
    }
}

impl Paged {
    /// The rows of the tiles that attend by pages in a load of `tile`-row tiles over `max_ctx` positions
    /// (0: none).
    pub(super) fn tiles(d: &IkDims, tile: u64, max_ctx: u64) -> u64 {
        let of = Self { rows: tile, kv: d.nkv, queries: d.gq, far: d.boff, pages: super::plan::chunks(d, max_ctx) };
        if d.pieced && !d.kv_fp8 && d.chunk == PAGE && (PAGES_FROM..=MOST).contains(&of.pages) && of.whole() && of.reached() { tile } else { 0 }
    }

    /// Whether its rows are whole units, and its bias rows lie as [`Self::unit`] reads them.
    fn whole(self) -> bool {
        self.rows > 0 && self.rows % RUN == 0 && self.heads() % 8 == 0 && (self.far + 1) % 32 == 0
    }

    /// Whether every launch reaches its elements with signed 32-bit offsets. A tile that computes all its scores
    /// at once has one tensor of rows x heads x positions. Here a softmax sees one unit against one page, and
    /// only the merge sees every page: [`WIDTH`] numbers of output and [`STATS`] of statistics a row of a head.
    // TODO(proof #1217): no tensor of a unit or of the merge has an element behind i32::MAX.
    fn reached(self) -> bool {
        self.elements().into_iter().all(pga_reaches)
    }

    /// Elements of the largest tensors: a unit's scores and bias rows, the parts and the statistics of a merge.
    fn elements(self) -> [Option<u64>; 4] {
        let merge = |each| pga_merge_elements(each, self.rows, self.heads(), self.pages);
        [pga_score_elements(RUN, PAGE), self.far.checked_add(1).and_then(|w| pga_bias_elements(RUN, 4, w)), merge(WIDTH), merge(STATS)]
    }

    /// The attention a graph's node asks for.
    // TODO(proof #1217): the node's tensors hold what the units of its pages read and write, and
    // nothing else.
    pub(super) fn of(n: &NodeIoView<'_>, params: &[u32]) -> Result<Self, String> {
        let bad = |what: &str| format!("{}: {what}", n.name);
        let ([q, bias, cursor, k, v], [parts, stats], &[t, far]) = (&n.inputs[..], &n.outputs[..], params) else {
            return Err(bad("signature of the pages"));
        };
        if [q, bias, cursor, k, v, parts, stats].map(|x| x.dtype) != [Ty::Bf16, Ty::Float, Ty::Int32, Ty::Bf16, Ty::Bf16, Ty::Float, Ty::Float] {
            return Err(bad("the formats of the pages"));
        }
        let (rows, far) = (u64::from(t), u64::from(far));
        let (&[_, r, kv], &[_, _, b]) = (q.dims, k.dims) else { return Err(bad("queries and keys")) };
        if rows == 0 || kv == 0 || r % rows != 0 || b == 0 || b % kv != 0 {
            return Err(bad("the shapes of the pages"));
        }
        let of = Self { rows, kv, queries: r / rows, far, pages: b / kv };
        let shapes: [&[u64]; 6] = [
            &[WIDTH, r, kv],
            &[4 * (far + 1), of.heads() / 8 * rows, 2],
            &[WIDTH, PAGE, b],
            &[WIDTH * kv, PAGE, of.pages],
            &[WIDTH, r, b],
            &[64, 2, r, b],
        ];
        if !of.whole() || !of.reached() || [q, bias, k, v, parts, stats].map(|x| x.dims) != shapes || cursor.bytes != 4 {
            return Err(bad("the shapes of the pages"));
        }
        Ok(of)
    }

    fn heads(self) -> u64 {
        self.kv * self.queries
    }

    /// Units of one page.
    fn units(self) -> u64 {
        self.heads() * self.rows / RUN
    }

    /// Nodes of a program of a group.
    pub(super) fn nodes(self) -> usize {
        (3 * self.units() * GROUP.min(self.pages)) as usize
    }

    /// SRAM the units take in turn.
    pub(super) fn sram() -> u64 {
        Places::bytes(PLACE, TURNS).expect("places of a unit")
    }

    /// Unit `i` of page `page` of the operation `op`: its three operations.
    // TODO(proof #1217): the units of a page cover every row of every query head once, and a unit
    // reads the queries, bias, keys and values of its own head, rows and page alone.
    fn unit(self, page: u64, i: u64, at: &[Span; 7], [scores, probs]: [Span; 2]) -> Result<[Piece; 3], String> {
        let e = |e: &dyn std::fmt::Display| format!("unit {i} of page {page}: {e}");
        let sub = |s: Span, from: u64, bytes: u64| s.subspan(from, bytes).map_err(|x| e(&x));
        let [queries, bias, cursor, keys, values, parts, stats] = *at;
        let runs = self.rows / RUN;
        let (head, first) = (i / runs, i % runs * RUN);
        let kv = head / self.queries;
        // (the rows of a head follow one another, the heads of a K/V head too)
        let row = i * RUN;
        let of_page = page * self.units() * RUN;
        let (one_page, line) = (PAGE * WIDTH * 2, WIDTH * 2);
        let run = |s: Span, bytes: u64| sub(s, (of_page + row) * bytes, RUN * bytes);
        let (m, n, k) = (RUN as u32, PAGE as u32, WIDTH as u32);
        let views = [sub(queries, row * line, RUN * line)?, sub(keys, (page * self.kv + kv) * one_page, one_page)?, scores];
        let score = f32_tiles(m, k, n, BLayout::Nk, [m, n], views).map_err(|x| e(&x))?;
        let (part, stat) = (run(parts, WIDTH * 4)?, run(stats, STATS * 4)?);
        let of_values = sub(values, page * self.kv * one_page, self.kv * one_page)?;
        let value = value_rows(self.kv, self.queries).value([kv, 1], m, probs, of_values, n, part).map_err(|x| e(&x))?;
        let [score] = <[_; 1]>::try_from(score).map_err(|_| e(&"scores of more than one tile"))?;
        // Head h's window lies in slice (h / 4) % 2 beside three others.
        let window = self.far + 1;
        let (wide, brow) = (4 * window, ((head >> 3) + ((head >> 2) & 1) * (self.heads() / 8)) * self.rows + first);
        let bias = sub(bias, (brow * wide + (head & 3) * window) * 4, ((RUN - 1) * wide + window) * 4)?;
        let bias = Tensor { buffer: bias, size: [window as u32, m, 1, 1, 1], stride: [1, wide as u32, 0, 0, 0] };
        let dense = |s: Span, dims: &[u32]| Tensor::dense(s, dims).map_err(|x| e(&x));
        let tensors = vec![dense(scores, &[n, m, 1])?, bias, dense(sub(cursor, 0, 4)?, &[1])?, dense(probs, &[n, m, 1])?, dense(stat, &[64, 2, m, 1])?];
        let behind = i32::try_from(first as i64 - (page * PAGE) as i64).map_err(|x| e(&x))?;
        let scalars = vec![m, behind as u32, 0, 0, 1, 1, self.far as u32, 128f32.powf(-0.5).to_bits()];
        let call = Call { kernel: K::Softmax, scalars, space: kernels::split([m, 1, 1, 1, 1])? };
        Ok([Piece::Scores(Operation::Fp32(score)), Piece::Softmax(call, tensors), Piece::Values(value)])
    }

    /// The pieces of the pages from `first` on, and what the SDK does not infer of their order: the units of
    /// a page after the other, their scores and probabilities in the places of `area` in turn.
    // TODO(proof #1217): every unit of every page has its three operations once, and none writes a
    // place an unfinished one still reads.
    pub(super) fn group(self, op: &Op, spans: &[Span], first: u64, area: Span) -> Result<(Vec<Piece>, Vec<(usize, usize)>), String> {
        let views: Vec<Span> = op.inputs.iter().chain(&op.outputs).map(|v: &Operand| bind::view(spans, v)).collect::<Result<_, _>>()?;
        let at: [Span; 7] = views.try_into().map_err(|_| format!("{}: operands of the pages", op.node))?;
        let units = GROUP.min(self.pages.saturating_sub(first)) * self.units();
        if units == 0 {
            return Err(format!("{}: page {first} of {}", op.node, self.pages));
        }
        let mut places = Places::cut(area, PLACE, TURNS).map_err(|e| e.to_string())?;
        let (mut out, mut edges, mut waiting) = (Vec::with_capacity(3 * units as usize), vec![], std::collections::VecDeque::new());
        for i in 0..units {
            let turn = i as usize % places.len();
            let [score, softmax, value] = self.unit(first + i / self.units(), i % self.units(), &at, [0, 1].map(|p| places.span(turn, p)))?;
            places.write(turn, 0, out.len(), &mut edges);
            out.push(score);
            places.read(turn, 0, out.len());
            places.write(turn, 1, out.len(), &mut edges);
            out.push(softmax);
            waiting.push_back((turn, value));
            while waiting.len() as u64 > if i + 1 == units { 0 } else { LAG } {
                let (turn, value) = waiting.pop_front().expect("a unit waits");
                places.read(turn, 1, out.len());
                out.push(value);
            }
        }
        Ok((out, edges))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 24 heads with a bias over 1,024 positions, as Inkling 2 Mini has.
    fn of(rows: u64, pages: u64) -> Paged {
        Paged { rows, kv: 8, queries: 3, far: 1023, pages }
    }

    #[test]
    fn every_launch_reaches_its_elements_at_the_largest_shape() {
        let most = u64::from(i32::MAX as u32);
        let widest = of(super::super::plan::MAX_TILE, MOST);
        // All scores of such a tile at once would not be addressable.
        assert_eq!(widest.rows * widest.heads() * PAGE * widest.pages, 6_442_450_944);
        assert_eq!(widest.elements(), [Some(2_097_152), Some(2_094_080), Some(201_326_592), Some(201_326_592)]);
        assert!(widest.reached() && widest.whole());
        // The merge is what ends it: at 682 pages, ten times the pages a load takes.
        assert!(of(1024, 682).reached() && !of(1024, 683).reached());
        assert!(128 * 1024 * 24 * 682 <= most && 128 * 1024 * 24 * 683 > most);
        assert!(!of(u64::MAX, 2).reached());
    }

    /// What a unit's launches are given ends inside those limits: their own tensors, not the caches'.
    #[test]
    fn a_unit_sees_its_own_rows_and_page() {
        let p = of(super::super::plan::MAX_TILE, MOST);
        let mut a = g2cf_exec::arena::Arena::hbm(0x1001_6000_0000_0000, 64 << 30).unwrap();
        let (rows, window) = (p.rows * p.heads(), p.far + 1);
        let sizes = [rows * WIDTH * 2, 4 * window * (p.heads() / 8) * p.rows * 2 * 4, 4, p.pages * p.kv * PAGE * WIDTH * 2, p.pages * p.kv * PAGE * WIDTH * 2, p.pages * rows * WIDTH * 4, p.pages * rows * STATS * 4];
        let at = sizes.map(|n| a.persistent(n, 128).unwrap());
        let places = PLACE.map(|n| a.persistent(n, 128).unwrap());
        for (page, unit) in [(0, 0), (p.pages - 1, p.units() - 1)] {
            let [_, Piece::Softmax(_, tensors), _] = p.unit(page, unit, &at, places).unwrap() else { panic!("a unit without its softmax") };
            for t in tensors {
                let last: u64 = (0..5).map(|i| u64::from(t.size[i] - 1) * u64::from(t.stride[i])).sum();
                assert!(last < u64::from(i32::MAX as u32), "{last}");
            }
        }
    }
}
